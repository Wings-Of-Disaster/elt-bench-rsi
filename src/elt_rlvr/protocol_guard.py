"""Optional bounded tool transport recovery; no task-specific SQL or answer access."""
from __future__ import annotations

import json
from pathlib import Path

from .environment import SYSTEM_PROMPT, loading_observation, table_catalog_observation

TOOLS = {'inspect', 'configure_load', 'run_load', 'sql', 'submit'}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key')
        result[key] = value
    return result


def _decode(text):
    action = json.loads(text, object_pairs_hook=_unique_object)
    if (not isinstance(action, dict) or set(action) != {'tool', 'args'}
            or action['tool'] not in TOOLS or not isinstance(action['args'], dict)):
        raise ValueError('Expected exactly tool and args in the JSON object')
    return action


def parse_action(text, finish, *, repair_object_closure=False):
    """Only missing final object braces can be repaired, after a completed response.

    Strings, SQL, numbers, property names and arguments are never inferred or changed.
    Token-limit responses never execute, even when their prefix parses as JSON.
    """
    if finish != 'stop':
        raise ValueError('Incomplete response')
    if not isinstance(text, str):
        raise ValueError('Response is not text')
    payload = text.strip()
    try:
        return _decode(payload), False
    except (ValueError, TypeError):
        if not repair_object_closure:
            raise ValueError('Invalid tool JSON') from None
    if not payload.startswith('{'):
        raise ValueError('Invalid tool JSON')
    stack, quoted, escaped = [], False, False
    for char in payload:
        if quoted:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in '{[':
            stack.append(char)
        elif char in '}]':
            if not stack or stack.pop() != ('{' if char == '}' else '['):
                raise ValueError('Invalid tool JSON')
    if quoted or not stack or len(stack) > 2 or any(c != '{' for c in stack):
        raise ValueError('Invalid tool JSON')
    try:
        return _decode(payload + '}' * len(stack)), True
    except (ValueError, TypeError):
        raise ValueError('Invalid tool JSON') from None


def source_profile(frame):
    """Bounded observed input values/types, without targets or grading state."""
    columns = []
    for name in list(frame.columns)[:12]:
        series = frame[name]
        observed = series.dropna().drop_duplicates()
        column = {'name': str(name), 'dtype': str(series.dtype),
                  'null_count': int(series.isna().sum()), 'distinct_count': len(observed)}
        if len(observed) <= 8:
            column['observed_values'] = [str(v)[:64] for v in observed.tolist()]
        columns.append(column)
    sample = [{str(k): (None if str(v) in ('nan', '<NA>', 'NaT') else str(v)[:64])
               for k, v in row.items()}
              for row in frame.iloc[:2, :12].to_dict('records')]
    return {'provenance': 'loaded_source_only', 'rows': len(frame),
            'column_count': len(frame.columns), 'columns': columns, 'sample_rows': sample}


REVIEW_PROTOCOL = '''Before final submission, review every listed public requirement.
Use the existing submit tool for review control, without finalizing the pipeline:
{"tool":"submit","args":{"semantic_review":{"phase":"plan","checks":[
{"requirement_id":"R1","sql":"MODEL-WRITTEN DISCREPANCY SELECT","rationale":"What this query checks"}]}}}
Register one or more checks at a time, eventually one distinct read-only
discrepancy query per requirement. Qualify target
columns in WHERE or HAVING, compare each directly with a source-derived expected
expression, and return only
violating rows. Recheck public comparison operators and numeric boundaries.
Counting thresholds require an aggregate and the stated comparison boundary.
Then execute each planned query through sql. SELECT 1 and unrelated inspection
queries do not cover requirements. Nonempty results require your own repair.
Every load or SQL mutation invalidates previous evidence; rerun the checks.
After all checks return zero violating rows, call submit with
{"semantic_review":{"phase":"confirm","evidence":[{"requirement_id":"R1",
"query_call":12,"interpretation":"Explain the observed zero-violation result"}]}}.
Cite the actual model-call IDs returned with probe observations. Then submit
with empty args. Review control never loads data or changes your SQL.'''


def _public_review_requirements(public):
    """Use the public specification only; never evaluator rows or grading state."""
    import yaml
    instruction = public.get('instruction', '')
    try:
        document = yaml.safe_load(instruction)
    except (ValueError, yaml.YAMLError):
        document = None
    requirements = []
    models = document.get('models', []) if isinstance(document, dict) else []
    models = models if isinstance(models, list) else []
    for target in public.get('targets', []):
        model = next((m for m in models if isinstance(m, dict) and m.get('name') == target), {})
        columns = model.get('columns', [])
        columns = columns if isinstance(columns, list) else []
        columns = [c for c in columns if isinstance(c, dict) and isinstance(c.get('name'), str)]
        if columns:
            for column in columns:
                requirements.append({'target': target, 'column': column['name'],
                    'text': column['name'] + '. ' + str(column.get('description', '')),
                    'target_context': str(model.get('description', '')),
                    'scope': 'public_column'})
        else:
            requirements.append({'target': target, 'column': None, 'text': instruction,
                                 'scope': 'public_target_instruction'})
    if not requirements or len(requirements) > 64:
        raise ValueError('Semantic review needs between one and 64 public requirements')
    return {f'R{i+1}': {'requirement_id': f'R{i+1}', **r}
            for i, r in enumerate(requirements)}


def _review_query(statement):
    import sqlglot
    from sqlglot import exp
    try:
        trees = sqlglot.parse(statement, read='duckdb')
    except (ValueError, sqlglot.errors.ParseError):
        return None
    forbidden = (exp.Create, exp.Insert, exp.Update, exp.Delete, exp.Merge,
                 exp.Drop, exp.Command, exp.Copy, exp.Into)
    if (len(trees) != 1 or not isinstance(trees[0], exp.Query)
            or any(isinstance(n, forbidden) for n in trees[0].walk())):
        return None
    return trees[0]


def _public_thresholds(text):
    import re
    words = dict(zip(('zero one two three four five six seven eight nine ten eleven '
                      'twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty').split(), range(21)))
    pattern = r'\b(no more than|not more than|no fewer than|not less than|more than|greater than|less than|fewer than|at least|at most)\s+(\d+|' + '|'.join(words) + r')\b'
    normalized = text.lower().replace('_', ' ')
    operators = {'no more than': 'LTE', 'not more than': 'LTE', 'no fewer than': 'GTE', 'not less than': 'GTE', 'more than': 'GT', 'greater than': 'GT', 'less than': 'LT',
                 'fewer than': 'LT', 'at least': 'GTE', 'at most': 'LTE'}
    return [(operators[phrase], int(value) if value.isdigit() else words[value])
            for phrase, value in re.findall(pattern, normalized)]


class _SemanticReview:
    """Evidence gate for model-authored checks, not a correctness oracle."""
    def __init__(self, public, events):
        self.requirements = _public_review_requirements(public)
        self.sources = {s['table'].lower() for s in public.get('sources', {}).values()}
        self.events = events
        self.revision = 0
        self.plan = {}
        self.probes = {}
        self.confirmed = False
        self.held = self.plans = self.invalidations = 0

    def feedback(self, **extra):
        return {'semantic_review': {'requirements': list(self.requirements.values()),
            'revision': self.revision, 'pending': sorted(set(self.requirements)-set(self.probes)),
            'confirmed': self.confirmed, **extra}}

    def validate_probe(self, check):
        from sqlglot import exp
        requirement = self.requirements[check['requirement_id']]
        tree = _review_query(check.get('sql', ''))
        if tree is None:
            raise ValueError('Each review probe must be one read-only SELECT query')
        from sqlglot.optimizer.simplify import simplify
        if any(isinstance(n, exp.Offset) for n in tree.walk()):
            raise ValueError('Review probes cannot skip violating rows with OFFSET')
        for limit in tree.find_all(exp.Limit):
            value = limit.expression
            if not isinstance(value, exp.Literal) or value.is_string or not value.this.isdigit() or int(value.this) < 1:
                raise ValueError('Review probe LIMIT must be a positive literal')
        tables = list(tree.find_all(exp.Table))
        target = requirement['target'].lower()
        if not any(t.name.lower() == target for t in tables) or not any(t.name.lower() in self.sources for t in tables):
            raise ValueError('A probe must relate its target to source tables')
        # Resolve each reference in its own SQL scope. CTE/outer aliases may
        # legally reuse the same spelling for different relations.
        from sqlglot.optimizer.scope import Scope, traverse_scope
        column_sources = {}
        for scope in traverse_scope(tree):
            for column in scope.columns:
                owner = scope
                while owner is not None:
                    relation = owner.sources.get(column.table)
                    if relation is not None:
                        column_sources[id(column)] = relation
                        break
                    owner = owner.parent
        def expand(expression, seen=frozenset()):
            fragments = [expression]
            for column in expression.find_all(exp.Column):
                relation = column_sources.get(id(column))
                if not isinstance(relation, Scope) or not isinstance(relation.expression, exp.Select):
                    continue
                key = (id(relation), column.name.lower())
                if key in seen:
                    continue
                projection = next((p for p in relation.expression.expressions
                                   if p.alias_or_name.lower() == column.name.lower()), None)
                if projection is not None:
                    value = projection.this if isinstance(projection, exp.Alias) else projection
                    fragments.extend(expand(value, seen | {key}))
            return fragments
        def from_target(column):
            relation = column_sources.get(id(column))
            return isinstance(relation, exp.Table) and relation.name.lower() == target
        filters = list(tree.find_all(exp.Where, exp.Having))
        for predicate in filters:
            reduced = simplify(predicate.this.copy())
            if isinstance(reduced, exp.Null) or (isinstance(reduced, exp.Boolean) and reduced.this is False):
                raise ValueError('A constant-empty filter cannot provide semantic evidence')
            for comparison in predicate.find_all(exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE):
                if comparison.this == comparison.expression:
                    raise ValueError('A reflexive comparison cannot provide discrepancy evidence')
        target_columns = {column.name.lower() for predicate in filters
                          for fragment in expand(predicate) for column in fragment.find_all(exp.Column)
                          if from_target(column)}
        required = [requirement['column']] if requirement['column'] else check.get('output_columns', [])
        if (not required or not all(isinstance(c, str) for c in required)
                or not set(c.lower() for c in required) <= target_columns):
            raise ValueError('Put each reviewed qualified target column directly in a discrepancy WHERE/HAVING')
        thresholds = _public_thresholds(requirement['text'])
        import re
        counting = re.search(r'\b(count|number of|how many|has (?:more|less|fewer) than)\b', requirement['text'].lower().replace('_', ' '))
        if thresholds and counting and not any(isinstance(n, (exp.Count, exp.Sum)) for n in tree.walk()):
            raise ValueError('Public counting thresholds require an explicit COUNT or SUM check')
        inverses = {'GT': 'LT', 'LT': 'GT', 'GTE': 'LTE', 'LTE': 'GTE'}
        for operator, number in thresholds:
            comparisons = list(tree.find_all(exp.GT, exp.GTE, exp.LT, exp.LTE))
            def literal(node):
                return isinstance(node, exp.Literal) and not node.is_string and node.this == str(number)
            if not any((type(n).__name__.upper() == operator and literal(n.expression))
                       or (type(n).__name__.upper() == inverses[operator] and literal(n.this))
                       for n in comparisons):
                raise ValueError('The probe must check the comparison operator and boundary in the public requirement')
        if thresholds and counting:
            # Trace named CTE projections so an unrelated COUNT elsewhere in
            # the query cannot satisfy a target's boundary check.
            def target_value(expression):
                names = {name.lower() for name in required}
                return any(c.name.lower() in names and from_target(c)
                           for fragment in expand(expression) for c in fragment.find_all(exp.Column))
            linked = False
            for predicate in filters:
                for comparison in predicate.find_all(exp.EQ, exp.NEQ, exp.NullSafeEQ, exp.NullSafeNEQ):
                    for actual, expected in [(comparison.this, comparison.expression),
                                             (comparison.expression, comparison.this)]:
                        if not target_value(actual):
                            continue
                        fragments = expand(expected)
                        if not any(isinstance(n, (exp.Count, exp.Sum)) for f in fragments for n in f.walk()):
                            continue
                        covered = True
                        for operator, number in thresholds:
                            candidates = [n for f in fragments for n in f.find_all(exp.GT, exp.GTE, exp.LT, exp.LTE)]
                            def number_literal(n):
                                return isinstance(n, exp.Literal) and not n.is_string and n.this == str(number)
                            covered &= any((type(n).__name__.upper() == operator and number_literal(n.expression))
                                           or (type(n).__name__.upper() == inverses[operator] and number_literal(n.this))
                                           for n in candidates)
                        linked |= covered
            if not linked:
                raise ValueError('Compare the target value directly against the source-derived aggregate and stated boundary; unrelated aggregates are not evidence')
        return tree.sql(dialect='duckdb')

    def intercept(self, action, call):
        if action['tool'] != 'submit':
            return None
        control = action['args'].get('semantic_review')
        if control is None and self.confirmed:
            return None
        event = {'call': call, 'generated_action': action, 'executed': False,
                 'revision': self.revision}
        try:
            if control is None:
                self.held += 1
                event['kind'] = 'semantic_review_submit_held'
                return self.feedback(submission_held=True, protocol_feedback=REVIEW_PROTOCOL)
            if not isinstance(control, dict):
                raise ValueError('semantic_review must be an object')
            if control.get('phase') == 'plan':
                checks = control.get('checks')
                if not isinstance(checks, list) or not 1 <= len(checks) <= len(self.requirements):
                    raise ValueError('Register between one and all listed requirements')
                planned, changed = dict(self.plan), set()
                for check in checks:
                    if (not isinstance(check, dict) or check.get('requirement_id') not in self.requirements
                            or check['requirement_id'] in changed
                            or not isinstance(check.get('rationale'), str) or len(check['rationale'].strip()) < 8):
                        raise ValueError('Each requirement needs a unique ID, query and explanatory rationale')
                    self.validate_probe(check)
                    planned[check['requirement_id']] = check; changed.add(check['requirement_id'])
                queries = [self.validate_probe(check) for check in planned.values()]
                if len(set(queries)) != len(queries):
                    raise ValueError('Each requirement needs a distinct scoped discrepancy query')
                self.plan, self.confirmed = planned, False
                for key in changed:
                    self.probes.pop(key, None)
                self.plans += 1
                event['kind'] = 'semantic_review_plan'
                return self.feedback(plan_accepted=True, protocol_feedback='Execute the planned queries. Only zero violating rows count as passing evidence.')
            if control.get('phase') == 'confirm':
                evidence = control.get('evidence')
                if not isinstance(evidence, list) or len(evidence) != len(self.requirements):
                    raise ValueError('Cite one successful query call for every requirement')
                cited = set()
                for item in evidence:
                    key = item.get('requirement_id') if isinstance(item, dict) else None
                    if (key not in self.probes or key in cited
                            or item.get('query_call') != self.probes[key]['call']
                            or not isinstance(item.get('interpretation'), str)
                            or len(item['interpretation'].strip()) < 8):
                        raise ValueError('Confirmation requires current successful query evidence and interpretation')
                    cited.add(key)
                if cited != set(self.requirements):
                    raise ValueError('Some public requirements have no successful evidence')
                self.confirmed = True
                event['kind'] = 'semantic_review_confirm'
                return self.feedback(review_confirmed=True, protocol_feedback='Submit with empty args to finalize the unchanged current pipeline.')
            raise ValueError('Use semantic_review phase plan or confirm')
        except (ValueError, TypeError, KeyError) as exc:
            event.update(kind='semantic_review_rejected', reason=str(exc))
            return self.feedback(error=str(exc), submission_held=True)
        finally:
            self.events.append(event)

    def observe(self, action, observation, call):
        statement = action['args'].get('statement') if action['tool'] == 'sql' else None
        readonly = isinstance(statement, str) and _review_query(statement) is not None
        if action['tool'] in ('configure_load', 'run_load') or (action['tool'] == 'sql' and not readonly):
            if self.plan or self.confirmed or self.probes:
                self.invalidations += 1
                self.events.append({'call': call, 'kind': 'semantic_review_invalidated',
                                    'generated_action': action, 'executed': True})
            self.revision += 1
            self.probes, self.confirmed = {}, False
        if not readonly or not self.plan:
            return
        for key, check in self.plan.items():
            if statement.strip() != check['sql'].strip():
                continue
            passed = 'error' not in observation and observation.get('rows') == []
            if passed:
                self.probes[key] = {'call': call, 'revision': self.revision}
            else:
                self.probes.pop(key, None); self.confirmed = False
            observation['semantic_review_probe'] = {'requirement_id': key, 'query_call': call,
                'revision': self.revision, 'zero_violation_rows': passed}
            self.events.append({'call': call, 'kind': 'semantic_review_probe',
                'generated_action': action, 'executed': True, 'requirement_id': key,
                'zero_violation_rows': passed, 'revision': self.revision})

    def summary(self):
        return {'enabled': True, 'requirements': len(self.requirements), 'plans': self.plans,
                'passed_probes': len(self.probes), 'confirmed': self.confirmed,
                'held_submits': self.held, 'invalidations': self.invalidations,
                'evidence_scope': 'model-authored public-spec discrepancy queries'}


def run_guarded_episode(core, client, output, *, max_turns=32, max_context_bytes=131072,
                        max_duplicate_sql_rejections=2, provide_source_profiles=True,
                        repair_object_closure=True, reject_repeated_sql=True,
                        system_prompt=None, provide_load_state=False, provide_table_catalog=False,
                        semantic_review=False):
    """Opt-in inference diagnostic. Caller owns the warehouse and must close it."""
    if min(max_turns, max_context_bytes, max_duplicate_sql_rejections) <= 0:
        raise ValueError('Positive budgets required')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    events = []
    initial = core.initial()
    review = _SemanticReview(initial, events) if semantic_review else None
    prompt = SYSTEM_PROMPT if system_prompt is None else system_prompt
    if review:
        prompt += '\n' + REVIEW_PROTOCOL
        initial = {**initial, **review.feedback()}
    messages = [{'role': 'system', 'content': prompt},
                {'role': 'user', 'content': json.dumps(initial, default=str)}]
    summary = {'task': core.task.name, 'official': bool(core.task.metadata.get('official')),
               'protocol': 'guarded-semantic-v4' if semantic_review else 'guarded-catalog-v3' if provide_table_catalog else 'guarded-aligned-v2' if system_prompt is not None or provide_load_state else 'guarded-v1', 'model': client.model, 'model_calls': 0,
               'reward': 0.0, 'optimizer_steps': 0, 'format_repairs': 0,
               'duplicate_sql_rejections': 0, 'stop_reason': 'max_turns'}
    failed_sql = set()
    try:
        for _ in range(max_turns):
            if len(json.dumps(messages).encode()) > max_context_bytes:
                summary['stop_reason'] = 'context_limit'
                break
            summary['model_calls'] += 1
            text, finish = client.complete(messages)
            messages.append({'role': 'assistant', 'content': text})
            if finish != 'stop' and '<think>' in text and '</think>' not in text:
                summary['stop_reason'] = 'thinking_token_limit'
                events.append({'call': summary['model_calls'], 'kind': 'incomplete_thinking',
                               'executed': False})
                break
            feedback = None
            try:
                action, repaired = parse_action(text, finish, repair_object_closure=repair_object_closure)
                if repaired:
                    summary['format_repairs'] += 1
                    events.append({'call': summary['model_calls'], 'kind': 'object_closure',
                                   'executed': True})
            except ValueError:
                action = {'tool': 'invalid', 'args': {}}
                feedback = {'error': 'Invalid or incomplete tool JSON',
                            'protocol_feedback': 'Return one complete JSON object with tool and args. '
                                                 'Close both the args object and the outer object.'}
            statement = action.get('args', {}).get('statement') if action['tool'] == 'sql' else None
            if reject_repeated_sql and isinstance(statement, str) and statement in failed_sql:
                summary['duplicate_sql_rejections'] += 1
                events.append({'call': summary['model_calls'], 'kind': 'repeated_failed_sql',
                               'generated_action': action, 'executed': False})
                action = {'tool': 'invalid', 'args': {}}
                feedback = {'error': 'Repeated SQL that already failed execution',
                            'protocol_feedback': 'Inspect the source values and column types with a '
                                                 'different read-only query, then revise the failed SQL.'}
            if review:
                held = review.intercept(action, summary['model_calls'])
                if held is not None:
                    messages.append({'role': 'user', 'content': json.dumps(held, default=str)})
                    continue
            result = core.step(action)
            if review:
                review.observe(action, result.observation, summary['model_calls'])
            if provide_source_profiles and action['tool'] == 'run_load' and 'error' not in result.observation:
                source_id = action['args'].get('source_id')
                if source_id in core.task.sources:
                    result.observation['source_profile'] = source_profile(core.broker.extract(source_id))
            if provide_load_state:
                result.observation.update(loading_observation(core))
            if provide_table_catalog:
                result.observation.update(table_catalog_observation(core))
            if feedback is not None:
                result.observation.update(feedback)
            if isinstance(statement, str) and 'error' in result.observation:
                failed_sql.add(statement)
            messages.append({'role': 'user', 'content': json.dumps(result.observation, default=str)})
            if result.done:
                summary.update(reward=result.reward, stop_reason='completed',
                               final_execution_metrics=result.metrics)
                break
            if summary['duplicate_sql_rejections'] >= max_duplicate_sql_rejections:
                summary['stop_reason'] = 'repeated_failed_sql_limit'
                break
    except BaseException as exc:
        summary.update(stop_reason='interrupted' if isinstance(exc, KeyboardInterrupt) else 'error',
                       error_type=type(exc).__name__)
        raise
    finally:
        summary.update(turns=core.steps, fresh_replay_verified=core.verified_submission)
        if review:
            summary['semantic_review'] = review.summary()
        core.dump(output / 'execution_trace.json')
        (output / 'messages.json').write_text(json.dumps(messages, indent=2) + '\n')
        (output / 'guard_events.json').write_text(json.dumps(events, indent=2) + '\n')
        (output / 'rollout_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary
