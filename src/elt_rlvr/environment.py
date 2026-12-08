"""Stateful, single-use ELT environment, independent of Tinker/tokenizers."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass

from .grading import grade
from .sources import SourceBroker
from .task import Task
from .warehouse import Warehouse, validate_sql

SYSTEM_PROMPT = '''You are a data engineer. Complete the ELT task with the provided tools.
Respond with exactly one JSON object {"tool": "NAME", "args": {...}} per turn.
Available tools
inspect with empty args returns the task, source schemas and target specification.
configure_load with source_id and mode="replace" configures a source-to-table load.
run_load with source_id extracts that configured source and loads its warehouse table.
sql with statement executes one SQL statement in the private warehouse namespace.
Only SELECT, CREATE TABLE/VIEW AS SELECT, and INSERT are supported. Use unqualified names.
submit with empty args finalizes your pipeline. The evaluator replays its loads and SQL
on a fresh warehouse and checks actual rows. No tools can read evaluator or answer files.
Use execution feedback to correct mistakes. Do not stop until you call submit.'''


def loading_observation(core):
    """Expose configured-but-unloaded sources without choosing a transformation."""
    loaded = {operation['load'] for operation in core.pipeline if 'load' in operation}
    pending = [source for source in core.configured if source not in loaded]
    if core.done or not pending:
        return {}
    return {'pending_data_loads': pending,
            'next_load_action': {'tool': 'run_load', 'args': {'source_id': pending[0]}}}


def table_catalog_observation(core):
    """Report public source mappings and relations created by successful actions."""
    from sqlglot import exp, parse_one
    from sqlglot.errors import ParseError
    source_tables = {source_id: spec['table'] for source_id, spec in core.task.sources.items()}
    loaded = {operation['load'] for operation in core.pipeline if 'load' in operation}
    created = set()
    for operation in core.pipeline:
        if 'sql' not in operation:
            continue
        try:
            statement = parse_one(operation['sql'], read='duckdb')
        except ParseError:
            continue
        target = statement.this
        if isinstance(target, exp.Schema):
            target = target.this
        if isinstance(statement, exp.Create) and isinstance(target, exp.Table):
            created.add(target.name)
    return {'sql_table_catalog': {
        'identifier_rule': 'SQL uses the unqualified table name; source_id is only a loading-tool identifier.',
        'source_id_to_sql_table': source_tables,
        'loaded_source_tables': sorted(source_tables[s] for s in loaded),
        'model_created_relations': sorted(created)}}


@dataclass
class Result:
    observation: dict
    reward: float = 0.0
    done: bool = False
    metrics: dict | None = None


class ELTEnvironment:
    def __init__(self, task: Task, factory, *, broker=None, max_steps=40, max_seconds=900):
        self.task, self.factory = task, factory
        self.broker = broker or SourceBroker(task.sources)
        self.warehouse: Warehouse = factory()
        self._owned_warehouses = [self.warehouse]
        self.cleanup_failures = []
        self.configured = {}
        self.pipeline = []
        self.steps, self.max_steps = 0, max_steps
        self.start, self.max_seconds = time.monotonic(), max_seconds
        self.done, self.closed = False, False
        self.trace = []
        self.verified_submission = False
        self.experience_codes = set()

    def initial(self):
        return self.task.public()

    def _error_observation(self, exc):
        # Driver errors can echo connection options. Keep ordinary SQL repair
        # feedback, but suppress any error containing configured credentials.
        import os
        from urllib.parse import unquote, urlsplit
        values = [value for key, value in os.environ.items()
                  if key.startswith("SNOWFLAKE_") or key in ("TINKER_API_KEY", "ELT_MONGODB_URI")]
        protected_keys = {"password", "user", "username", "connection_string",
                          "aws_access_key_id", "aws_secret_access_key"}
        values += [value for spec in self.task.sources.values()
                   for key, value in spec.get("options", {}).items()
                   if key.lower() in protected_keys and isinstance(value, str)]
        values += list(getattr(self.warehouse, "sensitive_values", ()))
        for value in tuple(values):
            if "://" in value:
                try:
                    uri = urlsplit(value)
                    values.extend(unquote(part) for part in (uri.username, uri.password) if part)
                except ValueError:
                    pass
        text = str(exc)
        if any(value and value in text for value in values):
            return {"error": type(exc).__name__, "message": "Tool failed; check configuration or retry"}
        return {"error": text[:1200]}

    def step(self, action: dict) -> Result:
        if self.done:
            raise RuntimeError("Episode already ended; create a new environment")
        self.steps += 1
        started = time.monotonic()
        reward, metrics = 0.0, {}
        if self.steps > self.max_steps or started - self.start > self.max_seconds:
            self.done = True
            reason = "max_turns" if self.steps > self.max_steps else "rollout_timeout"
            observation = {"error": "episode_limit", "reason": reason}
            self.trace.append({"step": self.steps, "action": action, "observation": observation,
                               "reward": 0.0, "done": True, "seconds": 0.0})
            return Result(observation, done=True, metrics={"stop/" + reason: 1})
        try:
            if not isinstance(action, dict) or set(action) != {"tool", "args"}:
                raise ValueError("Expected exactly tool and args")
            tool, args = action["tool"], action["args"]
            if not isinstance(args, dict):
                raise ValueError("args must be an object")
            if tool == "inspect" and not args:
                observation = self.task.public()
            elif tool == "configure_load":
                if set(args) != {"source_id", "mode"} or args["mode"] != "replace":
                    raise ValueError("Specify source_id and mode=replace")
                if args["source_id"] not in self.task.sources:
                    raise ValueError("Unknown source ID")
                self.configured[args["source_id"]] = args["mode"]
                observation = {"configured": args["source_id"]}
            elif tool == "run_load" and set(args) == {"source_id"}:
                source_id = args["source_id"]
                if source_id not in self.configured:
                    self.experience_codes.add("load_order")
                    raise ValueError("Configure this source before running it")
                frame = self.broker.extract(source_id)
                self.warehouse.load(self.task.sources[source_id]["table"], frame)
                self.pipeline.append({"load": source_id})
                observation = {"loaded": source_id, "rows": len(frame), "columns": list(frame.columns)}
            elif tool == "sql" and set(args) == {"statement"}:
                statement = validate_sql(args["statement"], self.warehouse.dialect)
                rows = self.warehouse.execute(statement)
                # Only successful SQL mutations are replayed. SELECT is useful
                # feedback, not part of the persistent submitted pipeline.
                import sqlglot
                from sqlglot import exp
                tree = sqlglot.parse_one(statement, read=self.warehouse.dialect)
                if isinstance(tree, (exp.Create, exp.Insert)):
                    self.pipeline.append({"sql": statement})
                    self.experience_codes.add("replayable_pipeline")
                    if next(tree.find_all(exp.Join), None) is not None:
                        self.experience_codes.add("join_transform")
                    if next(tree.find_all(exp.AggFunc), None) is not None:
                        self.experience_codes.add("aggregate_transform")
                observation = {"rows": rows, "row_limit": 100}
            elif tool == "submit" and not args:
                self.done = True
                fresh = self.factory()
                self._owned_warehouses.append(fresh)
                try:
                    for operation in self.pipeline:
                        if "load" in operation:
                            source = operation["load"]
                            fresh.load(self.task.sources[source]["table"], self.broker.extract(source))
                        else:
                            fresh.execute(operation["sql"])
                    result = grade(self.task, fresh, self.broker)
                finally:
                    fresh.close()
                    self._owned_warehouses.remove(fresh)
                reward = result.reward
                self.verified_submission = result.target_exact
                metrics = {"grade/" + k: float(v) for k, v in asdict(result).items()}
                metrics["stop/completed"] = 1
                observation = {"submitted": True, "reward": reward}
            else:
                raise ValueError("Unknown tool or invalid arguments")
        except ValueError as exc:
            if isinstance(action, dict) and action.get("tool") == "sql":
                self.experience_codes.add("sql_rejected")
            elif not isinstance(action, dict) or action.get("tool") != "run_load":
                self.experience_codes.add("action_format")
            observation = self._error_observation(exc)
        except Exception as exc:
            # SQL syntax/catalog errors help repair. Connector errors never
            # expose credential options, server addresses or secret values.
            if action.get("tool") == "sql":
                # Category only, never the SQL/error string or warehouse rows.
                code = {"CatalogException": "sql_catalog", "BinderException": "sql_binding",
                        "ParserException": "sql_syntax", "ParseError": "sql_syntax"}.get(type(exc).__name__)
                if code:
                    self.experience_codes.add(code)
                observation = self._error_observation(exc)
            else:
                observation = {"error": type(exc).__name__, "message": "Tool failed; check configuration or retry"}
            if self.done:
                reward = 0.0
        elapsed = time.monotonic() - started
        metrics["time/tool_seconds"] = elapsed
        self.trace.append({"step": self.steps, "action": action, "observation": observation,
                           "reward": reward, "done": self.done, "seconds": elapsed})
        return Result(observation, reward, self.done, metrics)

    def dump(self, path):
        from pathlib import Path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"task": self.task.name, "official": self.task.metadata.get("official", False),
                                        "destination": self.task.metadata.get("destination", self.warehouse.dialect),
                                        "pipeline": self.pipeline, "trace": self.trace,
                                        "fresh_replay_verified": self.verified_submission}, indent=2, default=str))

    def close(self):
        if not self.closed:
            pending, failures = [], []
            for warehouse in self._owned_warehouses:
                try:
                    warehouse.close()
                except Exception as exc:
                    pending.append(warehouse)
                    failures.append({"namespace": warehouse.namespace,
                                     "error_type": type(exc).__name__})
            self._owned_warehouses = pending
            self.cleanup_failures = failures
            self.closed = not pending
            if failures:
                names = ", ".join(item["namespace"] for item in failures)
                raise RuntimeError("Warehouse cleanup incomplete: " + names) from None
