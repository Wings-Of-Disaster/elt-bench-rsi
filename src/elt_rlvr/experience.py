"""Verifier-gated, data-free tool lessons shared between completed groups.

Only host-produced category codes cross this boundary. Neither SQL/text from a
model nor task specifications, query results, error messages or grading data are
accepted as memory content. This is an experience-iteration mechanism, not a
claim that the model has learned or recursively improved its weights.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4


MODES = ("off", "write-only", "read-only", "read-write")
# Fixed vocabulary: successful training traces select these lessons; they cannot
# insert instructions, row values, credentials or task-specific answer SQL.
LESSONS = {
    "load_order": "Configure a named source in replace mode before run_load; load the sources needed by the transformation before querying them.",
    "sql_catalog": "After a missing-table error, inspect the public source/table specification and confirm the required source has been loaded before retrying.",
    "sql_binding": "After a column or grouping error, check public column names, aliases and GROUP BY coverage rather than guessing identifiers.",
    "sql_syntax": "After a SQL parse error, simplify to one supported statement, check its syntax and rebuild incrementally.",
    "sql_rejected": "Use one supported unqualified SELECT, CREATE TABLE/VIEW AS SELECT or INSERT; external readers and arbitrary functions are unavailable.",
    "action_format": "Emit exactly one JSON tool object with tool and args, using only the documented tool names and argument keys.",
    "join_transform": "Some verified pipelines combine loaded sources with a join. Check join keys and row multiplicity against the current task before using that pattern.",
    "aggregate_transform": "Some verified pipelines aggregate joined or raw rows. Check the requested grouping and the handling of null aggregates for the current task.",
    "replayable_pipeline": "Persist the requested output with CREATE TABLE/VIEW AS SELECT or INSERT, then explicitly submit; a SELECT result alone is not a submitted pipeline.",
}


@dataclass(frozen=True)
class ExperienceSnapshot:
    revision: int = 0
    # Immutable code/count pairs; model-facing text is constructed only from the
    # trusted vocabulary above, never loaded free text.
    lessons: tuple[tuple[str, int], ...] = ()

    def prompt(self) -> str:
        if not self.lessons:
            return ""
        text = "\n".join(f"- {LESSONS[code]}" for code, _ in self.lessons)
        return ("\n\nTool experience from fresh-replay-verified training episodes "
                f"(frozen bank revision {self.revision}):\n{text}\n"
                "These are generic workflow examples. The current task specification "
                "determines which, if any, apply.")


class ExperienceStore:
    """Small local bank, scoped to a fixed training split and data origin.

    Pickle-safe: no persistent file handles, database connections or thread locks.
    Atomic replacement plus flock serializes writers in local multiprocess runs.
    A distributed deployment needs a shared filesystem with equivalent semantics
    or an alternate transactional store.
    """

    def __init__(self, path, training_tasks, *, heldout_tasks=(), origin="model"):
        self.path = str(Path(path).resolve())
        self.training_tasks = tuple(sorted(set(training_tasks)))
        if not self.training_tasks or set(self.training_tasks) & set(heldout_tasks):
            raise ValueError("Experience requires non-overlapping, nonempty training task IDs")
        if origin not in ("model", "scripted-diagnostic"):
            raise ValueError("Unknown experience origin")
        self.scope = hashlib.sha256(json.dumps(
            {"training_tasks": self.training_tasks, "origin": origin}, sort_keys=True
        ).encode()).hexdigest()

    def _empty(self):
        return {"schema": 1, "scope": self.scope, "revision": 0,
                "counts": {}, "seen": []}

    def _read(self):
        path = Path(self.path)
        if not path.exists():
            return self._empty()
        data = json.loads(path.read_text())
        if (not isinstance(data, dict)
                or set(data) != {"schema", "scope", "revision", "counts", "seen"}
                or data["schema"] != 1 or data["scope"] != self.scope):
            raise ValueError("Experience bank schema/training-split/origin mismatch")
        if (type(data["revision"]) is not int or data["revision"] < 0
                or not isinstance(data["counts"], dict)
                or any(k not in LESSONS or type(v) is not int or v <= 0
                       for k, v in data["counts"].items())
                or not isinstance(data["seen"], list)
                or any(not isinstance(s, str) or len(s) != 64
                       or any(c not in "0123456789abcdef" for c in s)
                       for s in data["seen"])):
            raise ValueError("Malformed experience bank")
        return data

    def snapshot(self, *, limit=6):
        if not 1 <= limit <= len(LESSONS):
            raise ValueError(f"Experience limit must be 1..{len(LESSONS)}")
        data = self._read()
        ranked = sorted(data["counts"].items(), key=lambda item: (-item[1], item[0]))
        return ExperienceSnapshot(data["revision"], tuple(ranked[:limit]))

    @contextmanager
    def _writer(self):
        path = Path(self.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(path) + ".lock", os.O_CREAT | os.O_RDWR, 0o600)
        with os.fdopen(fd, "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def commit_group(self, envs, group_id, *, split="train"):
        """Admit whole-group results only after rollout collection has completed.

        Does not inspect Task.gold/sources, raw traces, observations or SQL. The
        trusted core sets verified_submission only after successful fresh replay.
        """
        if split != "train":
            return 0
        admissions = []
        for index, env in enumerate(envs):
            if (env.task.name not in self.training_tasks
                    or env.done is not True or env.verified_submission is not True):
                continue
            codes = sorted(set(env.experience_codes) & LESSONS.keys())
            if codes:
                episode = hashlib.sha256(f"{group_id}:{index}".encode()).hexdigest()
                admissions.append((episode, codes))
        if not admissions:
            return 0
        with self._writer():
            data = self._read()
            count = 0
            for episode, codes in admissions:
                if episode in data["seen"]:
                    continue
                for code in codes:
                    data["counts"][code] = data["counts"].get(code, 0) + 1
                data["seen"].append(episode)
                count += 1
            if count:
                data["revision"] += 1
                data["seen"] = data["seen"][-8192:]
                target = Path(self.path)
                temp = target.with_name(target.name + "." + uuid4().hex + ".tmp")
                try:
                    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    with os.fdopen(fd, "w") as file:
                        json.dump(data, file, sort_keys=True)
                        file.flush()
                        os.fsync(file.fileno())
                    os.replace(temp, target)
                finally:
                    temp.unlink(missing_ok=True)
            return count


def reads(mode):
    if mode not in MODES:
        raise ValueError("Unknown experience mode")
    return mode in ("read-only", "read-write")


def writes(mode):
    if mode not in MODES:
        raise ValueError("Unknown experience mode")
    return mode in ("write-only", "read-write")
