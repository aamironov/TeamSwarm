# Synthetic performance measurements

Run from the repository root with the installed development environment. The
harness uses temporary SQLite databases, synthetic repositories/messages, fake
providers and a stub version snapshot. It disables `.env` loading, overrides
provider/database selection and disables response caching. It makes no live
model calls and does not use `teamswarm.db`. Fixture databases are removed after
the run; only numeric reports remain in the chosen output directory. Use a new
disposable output directory for each independent comparison.

## Commands and fixtures

```bash
.venv/bin/python -m benchmarks.profile_performance --help
.venv/bin/python -m benchmarks.profile_performance --output /tmp/teamswarm-perf-smoke --quick
.venv/bin/python -m benchmarks.profile_performance --output /tmp/teamswarm-perf-full
```

`--quick` is a smoke check, not acceptance evidence: one warmup and three timed
observations, one concurrent run, queue depth 10, history size 100, and 50 selected
Python files with 100 ignored files. Both modes also run two five-second idle
provider diagnostics. The full mode uses five warmups and thirty observations
per main scenario, run concurrency 1/10, queue depths 10/100/1,000/10,000,
usage/chat sizes 100/1,000/10,000, and 50/500 selected Python files with 10,000
ignored files. Standalone traversal uses 100 observations in full mode. Main
scenarios run with recorder instrumentation off and on. Assertions check usage
totals, ready-task selection, expired-lease recovery and expected outputs.

The CLI prints one JSON line per measured main scenario and writes
`results.json`. `--idle-only` and `--only` require an existing `results.json`
with the same quick/full mode. Preserve the original report and seed a copy:

```bash
mkdir -p /tmp/teamswarm-perf-repeat
cp /tmp/teamswarm-perf-full/results.json /tmp/teamswarm-perf-repeat/results.json
.venv/bin/python -m benchmarks.profile_performance --output /tmp/teamswarm-perf-repeat --idle-only
.venv/bin/python -m benchmarks.profile_performance --output /tmp/teamswarm-perf-repeat --only queue_claim_and_reset:1000,context_runtime_warm_with_revision:500
```

Use `--quick` on replacements only if the seed was quick, and select sizes
present in that mode. `--only` replaces matching `name:size` entries; it still
prepares other fixtures, runs the separate expiry check, and reruns traversal
and idle diagnostics. `--idle-only` skips the main scenario matrix but reruns
both diagnostics. These flags are not independent fresh-report modes.

Compare reports from the same host, interpreter, fixture sizes, settings and
revision conditions. Keep unrelated work quiet and compare correctness as well
as timing. Record runtime versions separately (`.venv/bin/python --version`,
`node --version`); the report records Python version, OS and architecture, but
not a complete hardware inventory. Compare instrumented and uninstrumented
pairs before interpreting overhead. A controlled before/after percentage is
`100 * (before - after) / before`; it is meaningful only for matching fixtures.

## Reading the metrics

| Metric | Meaning and limit |
| --- | --- |
| `seconds` | Whole operation wall seconds after warmup; p50 is the median, p95 the nearest-rank 95th percentile, plus count/max. Includes reset/serialization where the scenario name says so. |
| `phases` | Fixed-name numeric recorder samples: count/total over the recording interval, retained sample count and nearest-rank p50/p95/max over the bounded retained tail. Default capacity is 256 per phase; main harness scenarios use 4,096. Phases overlap; do not sum them into a total. |
| `queue_wait` | Batch-create-start to fake-provider-start proxy, including run creation and scheduling; not exact per-task queue residence. |
| `claim`, `lock_wait`, `recovery`, `finalization` | Measured orchestration scopes in seconds. Queue main-scenario wall time includes claim and fixture reset. A candidate limit does not bound database rows examined. |
| `context_revision`, `context_build`, `context_retrieval`, `context` | Manifest validation, index construction, retrieval and enclosing context wall scopes. Warm runtime measurements include fresh metadata validation. The cold scenario separately calls revision, build and retrieval. |
| `provider`, `provider_attempt`, `request`, `limiter_wait`, `retry`, `fallback` | Scope-dependent measurements. The fake harness records `retry` as an induced failure count; runtime retry/fallback scopes are seconds and include overlapping request work. Do not compare unlike scopes. Fake providers do not exercise actual limiter or SDK retry timing. |
| `sql` | Successful DBAPI execution count/time under SQL hooks. Failed/partly observed calls, rows returned/examined, lock ownership and query plans are not inferred. |
| `loop_lag` | Delay beyond a scheduled 5 ms probe sleep, in seconds; affected by host load and instrumentation. |
| `python_peak_bytes` / `memory` | `tracemalloc` peak Python allocations. Excludes native/OS/thread memory and prebuilt retained caches; not RSS or total working set. |
| `output_numeric` | Scenario-specific number: successful runs, fixture queue depth, JSON character count or retrieved item count. Queue depth is not rows scanned; JSON length is not HTTP/wire bytes. |
| `instrumentation_comparison` | Percent change in p50 with recorder enabled. Noise and `tracemalloc` overhead also affect these timings. |
| `idle_sql_per_second` | SQL calls during one five-second fake-provider window divided by measured window seconds. SQL hooks are on in both diagnostic modes solely to count churn. |
| `provider_return_to_dependent_provider_seconds` | Includes persistence, claim and context work after the fake provider returns; not notifier latency alone. |

The harness is a service-level measurement, not an HTTP/network benchmark.
Usage scenarios retain the full detailed response after aggregate budget/window
queries; chat sends retain full response history and add two messages per
observation. Queue fixtures block only the first `min(32, depth-1)` tasks.
SQLite results cannot establish PostgreSQL lock behavior. A single idle
observation is a diagnostic, not a latency distribution. Main scenarios run
under `tracemalloc`; standalone traversal does not. Synchronous cold traversal
can block loop probes, while the runtime context path uses the bounded cache
executor. Comparing a former uncached runtime with the cached path changes which
allocations fall inside the measured window; report retained and transient
memory separately. No benchmark result establishes model quality or live-model
throughput.

Production recorder instrumentation is disabled by default. Inject
`PerformanceRecorder(enabled=True)` into the service/provider/cache being
measured; there is no new environment toggle. SQL hooks and loop/memory probes
must be explicitly attached. Only fixed phase names and finite nonnegative
numbers are accepted; reports must exclude prompt/file/chat content, SQL text,
parameters, credentials and real workload data. Provider result timing metadata
may be available independently of recorder collection. SDK request duration is
wall time including SDK-internal retries. Ollama durations are optional reported
load/prompt-evaluation/generation seconds; missing values are unavailable, not
zero-duration work.

## Index upgrades and optional rollback

The six additive query indexes declared in `services/api/app/models.py` are:

| Index | Query purpose |
| --- | --- |
| `ix_task_queue_status_priority_id` | Queue status and priority/ID ordering. |
| `ix_task_queue_status_lease_id` | Expired lease recovery. |
| `ix_tasks_status_profile` | Active task/profile capacity counts. |
| `ix_tasks_run_status` | Per-run active/status counts. |
| `ix_usage_events_created_at` | Usage time-window selection. |
| `ix_chat_messages_chat_created_id` | Chat-local timestamp/ID history ordering. |

Startup installs them idempotently on existing SQLite/PostgreSQL tables;
SQLite legacy-column upgrades precede explicit index installation. Startup
schema work is serialized using SQLite `BEGIN IMMEDIATE` or a PostgreSQL
transaction advisory lock. The upgrade preserves rows and existing indexes.
Record repeat-upgrade and query-plan evidence separately for SQLite and
PostgreSQL, including preservation of existing rows and indexes. Review actual
plans against your workload before drawing production conclusions.

Reverting application code can retain these indexes. If index rollback is
explicitly needed, stop application writers and review this optional SQL against
the intended database/schema first. It drops only these six indexes and preserves
user tables/data; running current startup again recreates them. This is a
reference, not a command to execute against a real database during benchmarking.

```sql
DROP INDEX IF EXISTS ix_task_queue_status_priority_id;
DROP INDEX IF EXISTS ix_task_queue_status_lease_id;
DROP INDEX IF EXISTS ix_tasks_status_profile;
DROP INDEX IF EXISTS ix_tasks_run_status;
DROP INDEX IF EXISTS ix_usage_events_created_at;
DROP INDEX IF EXISTS ix_chat_messages_chat_created_id;
```

Keep all workers on the same scheduler version and concurrency settings.
Mixed-version scheduler rollout has not been verified and is unsupported.

## Dedicated verification tiers

The ordinary synthetic harness needs no external services. Focused local tests
can use an isolated default engine and mock provider:

```bash
TEAMSWARM_PROVIDER_MODE=mock TEAMSWARM_DATABASE_URL=sqlite+aiosqlite:///:memory: .venv/bin/python -m pytest -q services/api/tests/test_performance.py services/api/tests/test_code_context_cache.py services/api/tests/test_scheduler.py services/api/tests/test_dashboard_api.py
node --test apps/web/tests/polling.test.mjs
```

For PostgreSQL, first obtain explicit authorization for a local disposable
`postgresql+asyncpg` DSN and export it securely; do not reuse an application or
production database. Never print credentials or include them in reports.
`TEAMSWARM_TEST_POSTGRES_URL` is especially destructive: the concurrency tests
create **and drop application tables**, so the entire target database must be
disposable and exclusively reserved. With that variable explicitly set:

```bash
TEAMSWARM_PROVIDER_MODE=mock TEAMSWARM_DATABASE_URL=sqlite+aiosqlite:///:memory: .venv/bin/python -m pytest -q services/api/tests/test_queue_concurrency.py -k postgresql
```

The separate `TEAMSWARM_TEST_POSTGRES_PLAN_URL` enables synthetic query-plan
checks. They create temporary fixture tables and roll back; they do not migrate
application tables. Authorize and supply a disposable DSN for this tier too:

```bash
TEAMSWARM_PROVIDER_MODE=mock TEAMSWARM_DATABASE_URL=sqlite+aiosqlite:///:memory: .venv/bin/python -m pytest -q -s services/api/tests/test_db.py -k 'synthetic_query_plans and postgresql'
```

Without the respective explicit variable, those PostgreSQL cases skip. A skip
is not proof. Record PostgreSQL server/runtime versions and the executed cases,
including failures and skips. Do not set either variable for ordinary local checks.

The temporary-table plan checks cover simplified index shapes. Also execute
`EXPLAIN (ANALYZE, BUFFERS)` for the actual production ready-task SQL, including
its JSON dependency predicates, run/task joins and capacity gates, against
synthetic queues of 100, 1,000 and 10,000 tasks. Include blocked dependencies and
check selection correctness and the existing-table six-index upgrade separately.
Record actual rows, loops and filtering from those plans: the 32-candidate limit
does not bound rows scanned. Simplified temporary queries alone cannot establish
the production readiness query’s behavior or PostgreSQL locking correctness.

Actual React/browser integration also requires separate evidence. On an
authorized local browser session using mock data and an isolated database,
verify run start/progress/terminal outputs and final usage/trace; rapid run,
project and chat switches; slow and failed responses; hidden-tab pause/visible
resume; approval pause/restart; older-message loading; and truncated/full trace
loading. Confirm that slow requests never overlap refresh cycles and stale
responses never update a new selection. Exercise native document visibility
changes and record browser/version, scenario outcomes and the services/data used.
State whether the browser used compiled React with synthetic service responses,
a running application server, or live providers; evidence for one setup does not
establish the others. Controller unit tests and TypeScript checking do not
replace this browser matrix.

CI declares Python 3.12 and Node 20. Run the complete backend tests/lint,
web controller tests, typecheck and production build on the final combined
changes in those runtimes. Record exact Python, Node, Next.js and browser
versions alongside commands, exit codes, test counts and skipped tiers. A build
or passing suite from another runtime is evidence only for that runtime; a local
matching-runtime run does not establish that the hosted CI job ran.

Keep acceptance evidence tied to the checked source revision and environment.
Rerun affected suites after repairs and perform final combined checks only after
source writers are quiescent. Preserve failures and their subsequent rerun
results; do not treat earlier successes, quick smoke results, skipped PostgreSQL
cases or a production build alone as complete acceptance evidence.
