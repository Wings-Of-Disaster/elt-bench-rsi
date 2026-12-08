# ELT-Bench RSI

A stateful ELT environment, an execution-reward Tinker Cookbook recipe, and a
local teacher–learner experiment in which a researcher learns which generated
experience improves a learner.

The agent inspects a specification, configures and loads sources, writes SQL,
uses execution feedback, and submits a pipeline. Submission replays the pipeline
in a fresh warehouse before grading its actual state.

## Reviewer entry points

- Concise implementation design: [Google Doc](https://docs.google.com/document/d/1RrgzlcsTSZ8034Ppr1FHaa9b36AFtOjL9z9cK0tzknk) and [integrated repository design](docs/submission_design.txt).
- Required tests, commands and evidence: [docs/submission_checklist.txt](docs/submission_checklist.txt).
- Official cloud runs: [native-tool run](results/official_trains_free_native_20261208/service_receipt.json) and [semantic-review run](results/official_trains_free_semantic_review_20261208/service_receipt.json).
- Real execution-reward Tinker update: [optimizer receipt](results/tinker_free_step/receipt.json).
- Additional RSI study: [successor results](docs/successor_stage_results.txt).

## Status

| Deliverable | Measured status |
| --- | --- |
| Credential-free integration | 233 unique tests verified across the local-model and free-Tinker CPU environments; matrix in results/test_environment_matrix.json |
| Destination adapters | DuckDB, Snowflake and MotherDuck; MotherDuck connection/load/query/cleanup tested |
| Official credentialed ELT model rollout | Two fixed-free-model MotherDuck runs: reward 1.0, 7/7 exact columns, fresh replay verified; independent check 140/140 cells |
| Tinker optimization step | Completed one real step on the fixed free Inkling 2 Mini model; rewards [1,0,0,0]; typed optimizer acknowledgement in results/tinker_free_step |
| Local model optimization | Completed Qwen3-8B learner and researcher updates on synthetic execution-graded tasks |
| Current experiment | Original 64-step learner: 16/64 to48/64; new frozen16-step successor: P1 34/64, old-replay41/64, new-experience43/64 on independent audit_v2 |

The local model runs and the remote Tinker recipe have separate receipts. The
remote optimization requirement has one completed step on the fixed free model.

## Quick local integration

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[test]'
.venv/bin/python -m pytest -q
.venv/bin/python -m elt_rlvr.cli replay \
  --fixture fixtures/orders.json --actions fixtures/orders_actions.json \
  --output runs/local_integration
```

The integration performs real extraction, DuckDB loading, SQL, fresh replay and
grading without accounts or model API calls. Cookbook-specific tests require
the pinned training dependencies. Install the complete environment with:

```bash
bash scripts/bootstrap.sh
.venv/bin/python -m pytest -q
```

Bootstrap pins ELT-Bench and Tinker Cookbook revisions and installs dependencies.
For Qwen3, the tool-only default renderer is `qwen3_disable_thinking`; an explicit
`--renderer` selection is retained.
It does not start source services or cloud jobs.

## Real local teacher–learner experiment

Install the local model dependencies with `.venv/bin/pip install -e '.[local,test]'`
using the same Python environment, then run:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_parallel_teaching_rsi.py \
  --model /absolute/path/to/Qwen3-8B --output runs/contract_tools \
  --workers 8 --memory-fraction .75 \
  --tokens-per-slot 4096 --updates-per-slot 4 \
  --per-family 16 --probe-per-family 16 \
  --researcher-steps-per-state 8 --researcher-training-arms 00 AB \
  --exclude-failed-teaching-actions --state-conditioning-diagnostic \
  --teaching-contract-checks --teacher-thinking --teaching-attempts 4
```

This requires eight available GPUs and local Qwen3-8B weights. For a bounded
teacher-only diagnostic, add `--teaching-only` and use `--workers 1`.

The teacher generates full tool trajectories. Its SQL must execute correctly on
independent **training** counterexamples covering revision/event ordering,
status changes, local event IDs and duplicate history. Failures return training
input/output witnesses, without reference SQL. Teacher reasoning and recovery
costs are recorded separately. Only its generated final tool JSON is distilled
into the learner's original non-thinking tool protocol.

Four menus use exactly 8,192 supervised assistant tokens and eight learner
updates each. Actual execution-derived learner gains train the researcher's
finite-menu policy. Three learner states train that policy; two fresh learner
states evaluate it. Uniform and a fixed menu selected only on training states
use the same observed interventions and budgets. A fixed initial researcher can
also calibrate sequence-probability priors with `--calibrate-menu-prior`.

The tasks in these local studies are synthetic. The final audit pool is reserved
from teaching and policy selection. A separate training-only cross-weakness gate
requires genuinely crossed optimal menus before a larger adaptive-teaching test.

## Completed local results

Eight-seed results on a fixed evaluation panel, measured as percentage-point
change in learner success after teaching:

| Experiment | Trained researcher | Uniform | Training-selected fixed menu |
| --- | ---: | ---: | ---: |
| Prior-calibrated original courses | +5.25697 | +1.04980 | +6.05469 |
| Failed-tool-target masking | +0.68004 | +2.31934 | +8.10547 |

In the masking run, the trained researcher improves over its untrained policy
by +1.66145 points, seed-bootstrap 95% interval [+0.47390, +2.90905]. The stronger
fixed-menu results remain part of the comparison. The contract-gated seven-seed study has also completed. Its calibrated trained
policy yields +11.19519 points after teaching, uniform +9.40290, and the
training-selected fixed menu +11.16071. Relative to its calibrated starting
policy, training adds +1.79229 points. Six of seven fresh-state pairs have a
common optimal fixed menu. The first inner-dev group
for the seven admitted original seeds starts at 29.6875% success and reaches
41.29464% with menu 00; this is an initial learner-development measurement.
Original seed139 failed teacher admission and remains in the reliability record.

An earlier contract-gated teacher run generated 220 candidates, admitted two,
and produced no complete teaching triplet or learner update. A subsequent
reasoning diagnostic admitted A/B/O on their first attempts. Its complete
inference cost is retained alongside the failed runs.

## Execution-verified program memory

The released `learner-memory-A-AB` adapter has 64 actual optimizer updates and
65,536 supervised assistant tokens. It learns model-generated programs that
were admitted through fresh warehouse execution. Identifier-only rebinding
replays the same SQL logic on new **training** inputs. All 24 rebound course
instances pass independent execution verification; the model receives no oracle
rows in its training messages. Reproducing the three bundles gives identical
hashes to the original training inputs.

The first 32 updates learn version/status handling. A fresh optimizer then
performs 16 version updates and 16 as-of-boundary updates. The first resulting
A/AB branch was frozen before final audit. Both base and candidate execute the
same 64 final-audit tasks under identical batch8, ten-turn, source-profile
settings. This is one model seed and four disjoint data panels.

| Final-audit family | Base | Released learner |
| --- | ---: | ---: |
| Version/status | 0/16 | 16/16 |
| Join multiplicity | 0/16 | 0/16 |
| As-of boundaries | 0/16 | 16/16 |
| Null predicates | 16/16 | 16/16 |
| Total exact success | 16/64 (25%) | 48/64 (75%) |
| Mean execution reward | 0.502083 | 0.916667 |

The paired exact improvement is 50 percentage points. Parameter hashes match
between the training process, exported adapter, CPU reload and independent GPU
reload. Results and budget receipts are in
`results/memory_checkpoint_final_audit.json`.

The fixed 64-update scheme was repeated on 8/8 LoRA initialization seeds with the same 64 audit tasks. Exact successes were 46/64 (seed 71), 48/64 (seed 83), 45/64 (seed 97), 48/64 (seed 109), 47/64 (seed 113), 47/64 (seed 127), 46/64 (seed 139), 44/64 (seed 151). Mean exact success is 72.46094%, with sample standard deviation 2.19982 percentage points. These repeats perform 512 additional learner updates. The released checkpoint remains the first frozen seed 71 branch. Independent retraining gives different floating-point parameter bytes; exported-checkpoint reload and course-token hashes match exactly.

The state-construction pilot produced opposite real weaknesses. In the tested
four-menu matrices, AB remains a common optimal menu. Its measured additional
state-adaptive selection benefit is zero. AA/BB continuous-practice controls and
all failed candidates remain in the experiment record.

Reproduce the program memories and the 64-update learner on one available GPU:

```bash
PYTHONPATH=src .venv/bin/python scripts/prepare_program_memory.py \
  --model /absolute/path/to/Qwen3-8B --output runs/program_memory
PYTHONPATH=src .venv/bin/python scripts/run_memory_replay.py \
  --model /absolute/path/to/Qwen3-8B --memory runs/program_memory \
  --output runs/memory_learner
```

The saved course provenance is `fixtures/program_memory_sources.json`.
The new learner's separate official MotherDuck attempt makes eight model calls,
then stops after repeated failed SQL, with reward0. The earlier local-model guarded base result was reward0.885714 with six of seven
target columns. The later fixed-free-model official runs reached reward1.0 and
seven of seven columns, with fresh replay verified. These cloud attempts and all local optimization receipts are separate
from the separately recorded free Tinker service step.

## Successor experience and learner-utility gate

A stronger, frozen Qwen3-14B teacher produced four TRAIN candidates. Two as-of
programs passed their source task and three independent execution contracts.
Both use the same lateral-selection approach. The two null-predicate candidates
omitted zero-member groups. Teacher generation used 925 completion tokens.

We tested these programs from the same frozen P1 learner with matched budgets.
Sixteen updates of only the new as-of course solved18/18 as-of TRAIN probes but
lost both version/status probes. Alternating eight version-memory updates with
eight as-of updates retained those skills. Each arm used16,384 supervised tokens.
Four distinct TRAIN course-instance sets reproduced old-memory21/24 and
new-experience22/24, with version/status2/2 retained in each pair.

The first mixed-course P2 checkpoints were frozen before replication and the new
audit. Audit_v2 uses64 fresh instances,16 per family, balanced between original
and described-namespace inputs. Four null-predicate cases contain fully blocked
groups. No audit instance enters teaching or model selection.

| Audit_v2 policy | Version/status | Joins | As-of | Nulls | Exact total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pretrained P0 | 0/16 | 0/16 | 0/16 | 12/16 | 12/64 |
| Original P1 | 16/16 | 0/16 | 6/16 | 12/16 | 34/64 |
| P2 with old experience | 16/16 | 0/16 | 13/16 | 12/16 | 41/64 |
| P2 with new experience | 16/16 | 0/16 | 15/16 | 12/16 | 43/64 |

The new P2 gains nine paired successes and loses zero relative to P1. Relative
to the matched old-experience P2, it gains two and loses zero. It generates12,571
completion tokens versus P1's17,457 on the same panel.

On a separate, equally budgeted successor-teacher TRAIN cohort, P1 admitted3/16
self-generated programs, P2-old8/16 and P2-new8/16. All admitted programs are
as-of solutions; null-predicate admission is zero. Initial P0/P1 studies and
bounded repairs produced0/60 admissions and remain in the cost ledger.

The exported successor is `checkpoints/learner-memory-P2-strongteacher-rehearsal`.
Its144 adapter tensors are finite and its parameter digest matches training,
CPU reload and the independent audit workers. The original adapter and audit
remain in the release. Detailed results are in `results/audit_v2_complete.json`,
`results/successor_teacher_quality.json` and `results/student_course_utility.json`.

## Bounded protocol diagnostics

Three eight-GPU comparisons completed in 66.05, 86.39 and 116.66 seconds. Each
worker loaded its model once and reused it across four inference conditions.
On eight new training instances, the selected adapter solved 6/8 with strict
transport and 8/8 with observed source profiles. The matched base solved 8/8
strict and 7/8 with profiles. A separate four-family comparison measured 1/8
exact for adapter strict and 2/8 with profiles, while base strict solved 1/8.
All these comparisons perform zero optimizer updates and retain failed cases.

The optional `guarded-v1` runner adds source observations, bounded object-closure
repair, thinking truncation limits and repeated-failed-SQL limits. It supplies no
transformation SQL or expected target rows. Numeric results and model identities
are in `results/round4_and_protocol_results.json`.

## Official task and Tinker commands

Provision the official raw source files/services using the upstream
[ELT-Bench setup](https://github.com/uiuc-kang-lab/ELT-Bench). Keep its evaluator
and target data outside the model-visible tools. Configure credentials privately
using the variable names in `.env.example`, then check prerequisites:

```bash
.venv/bin/python -m elt_rlvr.cli doctor --tasks trains \
  --destination motherduck --output runs/readiness.json
```

The following commands use the real Tinker service and a credentialed warehouse:

```bash
.venv/bin/python -m elt_rlvr.cli rollout \
  --destination motherduck --benchmark-root vendor/ELT-Bench \
  --gold-root vendor/ground_truth/gt_snowflake --tasks trains \
  --model "$ELT_MODEL_ID" --output runs/official_rollout

.venv/bin/python -m elt_rlvr.cli train \
  --destination motherduck --benchmark-root vendor/ELT-Bench \
  --gold-root vendor/ground_truth/gt_snowflake --tasks trains \
  --model "$ELT_MODEL_ID" --steps 1 --group-size 4 \
  --output runs/official_tinker_step
```

Snowflake uses the same commands with `--destination snowflake`. Both destinations
need their own private credentials and source access. One genuine execution-reward Tinker step has completed on the fixed free model. The earlier recorded
local-model credentialed cloud rollout is in `results/official_credentialed_rollout.json`;
its full target verification is false. Source hashes and export steps are in
`docs/official_source_provenance.txt`.

## Earlier local-model official task replay

The input preparation command reads only the original BIRD SQLite and exports
its two source tables without changing values. The prepared cars/train CSV
hashes match those used in the recorded official runs.

```bash
.venv/bin/python scripts/prepare_official_trains_inputs.py \
  --sqlite /absolute/path/to/trains.sqlite --output runs/trains_sources
CUDA_VISIBLE_DEVICES=0 MOTHERDUCK_CREDENTIALS_FILE=/absolute/private/account.json \
  PYTHONPATH=src .venv/bin/python scripts/run_official_trains_local.py \
  --raw-root runs/trains_sources \
  --source-receipt runs/trains_sources/source_receipt.json \
  --benchmark-root vendor/ELT-Bench --gold-root /absolute/path/to/gt_snowflake \
  --base-model /absolute/path/to/Qwen3-14B --model-label Qwen3-14B \
  --protocol-guard --protocol-config configs/guarded_catalog_v3.json \
  --output runs/official_local
```

Add `--prepare-only` to validate the public task and source hashes without
loading model weights, reading credentials or calling a cloud service.
The recorded14B base run made8 model calls, scored0.885714 with6/7 target columns,
and cleaned its private cloud namespace. Full-target replay verification is false.

## Fixed free-model Tinker optimizer receipt

```bash
bash scripts/bootstrap_free_tinker.sh
.venv-tinker-free/bin/python scripts/run_tinker_free_optimizer_step.py \
  --execute --key-file /absolute/private/plain_key \
  --output-root runs/free_optimizer_step
```

This entry fixes the model to
`thinkingmachines/Inkling-2-Mini:peft:65536:free`. It runs actual execution-reward
rollouts, rejects zero-advantage data, and awaits the typed forward/backward and
optimizer responses. It creates one temporary sampling snapshot and requests no
persistent checkpoint. A fresh output directory records rewards, advantages,
datum hashes and the acknowledged optimizer count. The December8 run completed
one step with rewards[1,0,0,0],13 datums and7094 nonzero-advantage tokens.
Both typed service responses succeeded; evidence is in results/tinker_free_step.

## Code map and design

- `src/elt_rlvr/environment.py`: state, tools, terminal conditions and fresh replay.
- `sources.py`, `task.py`: source extraction and official/local task loading.
- `warehouse.py`, `motherduck_warehouse.py`: destination-specific load/execute/fetch/close.
- `grading.py`: execution reward and strict schema/multiset verification.
- `tinker_recipe.py`: Cookbook environment/dataset adapters and actual RL entrypoint.
- `teaching_trials.py`, `teaching_validation.py`: equal-budget interventions, teacher admission and researcher updates.
- `cached_research.py`, `cross_weakness.py`: prior calibration and adaptive-teaching diagnostics.
- `docs/implementation_design.txt`: concise implementation design.

SQL has no shell, evaluator, credential or arbitrary network tool. A parsed
single-statement allowlist restricts external readers, cross-namespace access and
privilege-changing operations. Each rollout owns its warehouse. Source snapshots
remain immutable. Extra output columns reduce dense reward and fail strict
verification. Failed tool targets are excluded from imitation. Training data,
protected evaluation panels and real optimizer receipts remain separately bound
by hashes.

## Checkpoint verification

The original learner is `checkpoints/learner-memory-A-AB`, with its training,
final-audit and reload receipts alongside the adapter. Its actual adapter digest
is `023483aad5d77f244fccb2079206d21882dfdd1450c317489aeb7240cfc4a8da`.
The base-bound digest is
`7e0f341fb017bed56bd3ef106710d5728dc1b4c5730a18fb1c85911c423220e1`.


`results/checkpoint_manifest.json` records the learner and research-controller
candidates with their exact base bindings and development results. The earlier
learner adapter is retained in `checkpoints/learner-seed127-00`. It uses eight
updates and 8,192 supervised tokens and scores 50% versus its parent 29.6875% on
the fixed 64-task inner-dev panel. Its research-dev/final-audit results are pending.
Run `scripts/verify_adapter.py` with an adapter path, local base
model path, base SHA256 and expected bound parameter SHA256 from the manifest.
The verifier materializes every adapter tensor in the exact architecture on
CPU, checks shape/finiteness and reproduces the training receipt hash. It does
not run model inference or rehash the operator's base weight files.

The current successor is `checkpoints/learner-memory-P2-strongteacher-rehearsal`, selected from the first mixed TRAIN pilot. It adds16 updates and16,384 supervised tokens to P1. Its adapter parameter SHA256 is `9ed460530eb1cd9128e3713686ed15722a334a04104c6d6276e5baff8ab15e90`; the base-bound digest is `589a7b05b8a1e93c25d3d10f0f7b3c11106f7b9f4f6c3eca72ca925db99405bd`. CPU architecture materialization and independent GPU audit reload match those hashes.

## Repaired free-model official execution, December 8

The fixed free Inkling 2 Mini model solved the original official trains task on
MotherDuck twice. Both runs scored reward 1.0, seven of seven exact target
columns, and passed fresh-database replay. The first used 19 model calls; the
second used 30 calls with seven model-authored semantic probes. Cloud databases
were cleaned up. An independent replay matched all 140 target cells and checked
long-car counts 2, 3 and 4, yielding flags 0, 1 and 1.

Native single-tool calls now preserve SQL arguments and receive correctly typed
tool feedback. Optional semantic review uses public requirements, model-authored
discrepancy queries, actual execution evidence and explicit confirmation. It is
off by default and uses the same five tools. The grader and original input files
were unchanged. Both live runs are in results/official_trains_free_*_20261208.
The final hardened guard also passed exact replay of the 30 recorded actions in
a fresh local warehouse, with zero additional model or cloud calls. That replay
is recorded separately in results/semantic_review_recorded_replay_20261208.

These are free-model inference results, separate from the local learner study
and the previously acknowledged one-step Tinker optimization. After the tool
fix, 12/12 diagnostic Tinker rollouts succeeded. All rewards were 1, so centered
advantages were zero and no additional optimizer step was applied.

```bash
PYTHONPATH=src .venv-tinker-free/bin/python scripts/run_official_trains_tinker_free.py \
  --execute --key-file /private/plain_key \
  --motherduck-credentials-file /private/motherduck.json \
  --raw-root /path/to/prepared_source \
  --source-receipt /path/to/source_receipt.json \
  --benchmark-root vendor/ELT-Bench --gold-root /path/to/gt_snowflake \
  --semantic-review --output runs/official_free_verified
```

Without --execute, the script checks source hashes without reading credentials
or calling the model or cloud warehouse. Paid model overrides are unavailable.
