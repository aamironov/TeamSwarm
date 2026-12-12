# Durable execution operator guide

TeamSwarm defaults to the local SQL queue. Opt-in Temporal execution uses the
same SQL graph, scheduler, permissions, artifacts, usage and application status.
The dedicated worker runs the SQL dispatch relay and the two Temporal activities.
The API and local workers can start without connecting to Temporal.

## Configure the API and worker

| Setting | Default | Accepted values |
| --- | --- | --- |
| `TEAMSWARM_WORKFLOW_BACKEND` | `local` | `local` or `temporal`. Selects the backend for new API admissions. |
| `TEAMSWARM_TEMPORAL_ADDRESS` | `localhost:7233` | Host and port, including bracketed IPv6. Use a bare address without a scheme, path or credentials. `TEMPORAL_ADDRESS` is a lower-priority alias. |
| `TEAMSWARM_TEMPORAL_NAMESPACE` | `default` | 1–128 ASCII letters, digits, underscores, periods or hyphens, starting with a letter or digit. |
| `TEAMSWARM_TEMPORAL_TASK_QUEUE` | `teamswarm` | Same label rules as the namespace. |
| `TEAMSWARM_TEMPORAL_DISPATCH_POLL_SECONDS` | `1` | Greater than 0, up to 2 seconds. |
| `TEAMSWARM_TEMPORAL_RPC_TIMEOUT_SECONDS` | `1` | Greater than 0, up to 2 seconds. |
| `TEAMSWARM_TEMPORAL_RELAY_LEASE_SECONDS` | `3` | Greater than the RPC timeout, up to 15 seconds. |
| `TEAMSWARM_TEMPORAL_RELAY_CONCURRENCY` | `4` | 1–32 relay slots, shared by dispatch and reconciliation. |
| `TEAMSWARM_TEMPORAL_RECONCILE_SECONDS` | `30` | Greater than 0, up to 30 seconds. |

Use the same SQL database and scheduler capacity settings across API, local
workers and Temporal workers. Each Temporal worker must use the original
normalized address, namespace and task queue for the registered runs it serves.
A run using a workspace needs the same persisted absolute path available to the
worker and inside `TEAMSWARM_PROJECT_CONTEXT_ROOTS`. A missing or disallowed
workspace blocks its run. Use the usual provider settings for the workers that
execute tasks. [TeamSwarm setup](../README.md)

For an existing installation, follow the rollout sequence below before enabling
Temporal admissions. This example uses the default route and an existing Temporal
server with a namespace retention of at least 24 hours. Run both commands from
the repository root in separate terminals with the shared SQL and workspace
settings already configured.

```bash
TEAMSWARM_WORKFLOW_BACKEND=local TEAMSWARM_TEMPORAL_ADDRESS=localhost:7233 \
  TEAMSWARM_TEMPORAL_NAMESPACE=default TEAMSWARM_TEMPORAL_TASK_QUEUE=teamswarm \
  uv run python -m services.worker.worker
```

```bash
TEAMSWARM_WORKFLOW_BACKEND=temporal TEAMSWARM_TEMPORAL_ADDRESS=localhost:7233 \
  TEAMSWARM_TEMPORAL_NAMESPACE=default TEAMSWARM_TEMPORAL_TASK_QUEUE=teamswarm \
  uv run uvicorn services.api.app.main:app --port 8000
```

The dedicated worker command services its configured route even if its
`TEAMSWARM_WORKFLOW_BACKEND` is `local`. Keep local execution capacity for any
local runs, either inline in the API or via `python -m services.worker.local_worker`.

## Admission and dispatch

`POST /runs` commits the complete graph, optional accepted `idempotency_key`,
and Temporal registration with its dispatch intent in one SQL transaction. The
existing run response confirms SQL admission. A Temporal outage can leave a run
awaiting dispatch after the API has returned. Replaying an accepted key returns
its canonical run before planning. Concurrent first submissions can both plan
and incur provider charges before SQL accepts one graph.

Registration presence determines ownership. Runs without a registration,
including older runs, remain local. A registered run keeps its route fingerprint
and stable `teamswarm-run-<run UUID>` workflow ID for its lifetime. Configuration
changes affect new admissions. Local workers and Temporal workers claim, recover
and finalize only their own runs, while capacity limits count work across both
backends.

The relay reserves SQL intent before making RPCs and renews its live token before
each call. Dispatch retry backoff is capped at 3 seconds. With available relay
capacity, the configured poll and backoff target a next attempt within 5 seconds
of eligible work. Backlogs, outages and multi-RPC proof checks can extend the
time until a workflow starts.

Before the first Start, SQL binds the server's actual namespace UUID, verified
retention of at least 24 hours, and a fixed 300-second proof window. Retain at
least the original verified retention and keep clock skew within 30 seconds
while a Start remains ambiguous. Only a positive Temporal `NOT_FOUND`, the same
namespace and retention proof, and a still-open original window permit another
Start for the same ID. A timeout or other unavailable lookup pauses sends and
leaves read-only reconciliation due. A positive observation can still adopt
the matching first execution chain after the window expires. A Start reply or
`ALREADY_EXISTS` leads to Describe for identity proof. A first activity attestation
uses Describe pinned to its current execution and then a fresh server namespace
UUID. The latched first execution UUID survives continuation. Closed IDs are
never reused, and a closed or missing established coordinator cannot be replaced
automatically. SQL intent that can be proven untouched can wait through an outage.

Approval, rejection and cancellation commit in SQL with a new wake generation.
The relay delivers that generation, and the workflow re-reads SQL when it wakes.
Delayed and duplicate wakes can trigger a recheck. The approval decision remains
in SQL and approval waits hold no activity slot or periodic workflow timer. An
independent read-only sweep, every 30 seconds by default, checks acknowledged
coordinators, including parked ones and terminal runs with outstanding cleanup.
It shares relay capacity with dispatch and adds no activity to a parked workflow.
An open coordinator with terminal SQL still receives a required wake so it can
observe the decision and drain known cleanup. Draining requires confirmed closure
and settled SQL work, or proof that an untouched, terminal run with no cleanup
never sent Start.

## Work, cancellation and cleanup

- `teamswarm.inspect_run` inspects SQL, reconciles committed evidence and names
  up to three ready queue targets within shared capacity, or one finalizer.
  `teamswarm.advance_run` requalifies and advances only the named target. A stale
  selection returns to inspection. Workflow and activity payloads carry bounded
  identities, statuses, codes and generations. Application content stays in SQL
  and the workspace. At safe idle boundaries, the workflow continues as new
  after 128 turns, at 1,024 history events, or when the SDK suggests it. The next
  execution carries the same run identity and re-reads SQL.
- Inspect has a 10-second timeout and up to three SDK deliveries. Advance has up
  to two SDK deliveries. Each gets its own physical delivery identity. The
  persisted task policy pins one or two outer application attempts, with the
  second available under the configured known-failure policy. Inner provider,
  tool and command steps are tracked within an outer attempt. A tool conversation
  can involve several provider calls within one outer attempt. SDK delivery
  retries leave the application's attempt count and fallback limit in place.
- Live SQL owners are allowed to drain, committed outcomes are reused, and
  provably unstarted work can proceed. SQL records an admission marker before
  external work. Unknown provider, tool, command, Git or rollback outcomes fence
  further work, including automatic replay or fallback, and fail a run that is
  still nonterminal. An intermediate receipt preserves evidence but may leave
  the conversation unsafe to resume. Recorded usage remains available. A missing
  provider outcome leaves any unobserved usage or cost unknown.
- Advance uses an immediate SDK heartbeat and then a 5-second interval, with a
  30-second heartbeat timeout. The runtime independently renews exact SQL task
  or finalizer leases at the smaller of 10 seconds or one-third of
  `TEAMSWARM_TASK_LEASE_SECONDS` (default `120`). Task start-to-close deadlines
  use bounded classes from 1 to 24 hours, based on the attempt, provider and tool
  envelope. Snapshot and rollback activities use 5 minutes. The worker's local
  monotonic deadline and loss of authority stop further admission and renewal.
  An already admitted operation can still finish physically.
- Cancel or reject through the existing API. Terminal cancellation is repeatable
  without another decision. Approval outside a waiting gate returns HTTP 409.
  SQL preserves admitted ownership while fencing new work. An exact late receipt
  can record evidence while the existing application outcome stays terminal.
- Cleanup can roll back one exact successful, pending write receipt at a time in
  reverse order. Live or uncertain owners fence cleanup. A known rollback conflict
  or failure permits the remaining known targets to be processed, then leaves a
  cleanup failure. An uncertain rollback stops further compensation. A snapshot
  admitted at cancellation, or an unapplied settled snapshot, can require operator
  follow-up. Keep its evidence and avoid speculative Git reversal or compensation.
- Stop the dedicated worker with SIGTERM or Ctrl-C. It stops admitting effects
  and relay RPCs, requests SDK shutdown and drains owned work before disposing
  resources. The SDK grace target is 30 seconds. Admitted noninterruptible work
  and receipt recording can take longer. If a process is killed, recovery must
  classify the persisted ownership and evidence before proceeding.

## Read readiness and execution state

`GET /health` retains its existing process response. The additive reads below
query SQL only, so they can be used during a Temporal outage. Existing run,
progress, usage, trace, chat, catalog and task-conversion responses retain their
existing shapes.

```bash
curl -fsS http://localhost:8000/health/ready
curl -fsS "http://localhost:8000/runs/${RUN_ID}/execution"
```

`GET /health/ready` returns HTTP 200 for successful SQL reads and HTTP 503 when
SQL is unavailable. `status` is `ready` or `unavailable`, and `database` is
`available` or `unavailable`. `admission_backend` is `local` or `temporal`.
`route_fingerprint` is a 64-character hash for Temporal admissions and `null`
for local admissions. `temporal` is `null` when SQL is unavailable. Otherwise it
reports these counts across all persisted registrations, including other routes
and registrations that remain when admissions are local.

- `registered_runs`, `awaiting_start`, `open_coordinators`, `approval_paused`
- `wake_pending`, which counts open coordinators with a generation still to deliver
- `blocked`, `uncertain` (disjoint counts), `cleanup_pending`, `cleanup_blocked`
- `oldest_awaiting_start_age_seconds`, which is `null` when no start is pending

`GET /runs/{run_id}/execution` returns HTTP 200 for a known run, 404 for an
unknown one and 503 with fixed detail `Database unavailable` on SQL failure. It
reports `run_id`, `backend`, `application_status`, `execution_state`,
`age_seconds`, `queued_tasks`, `claimed_tasks` and `temporal`. `execution_state`
is one of `accepted`, `awaiting_dispatch`, `active`, `approval_paused`, `terminal`,
`blocked` or `uncertain`. Use `application_status` for the application outcome.
A terminal application can still have cleanup or transport follow-up. On a local
run `temporal` is `null`. Otherwise it contains these fields.

| Fields | Meaning |
| --- | --- |
| `route_fingerprint` | Original normalized route hash. |
| `start_phase` | `pending`, `possibly_sent`, `acknowledged`, `drained` or `blocked`. |
| `coordinator_state` | `unknown`, `open`, `closed` or `missing`. |
| `cleanup_phase` | `none`, `pending`, `settled`, `uncertain` or `blocked`. |
| `diagnostic_code`, `uncertainty_code`, `cleanup_diagnostic_code` | Latest bounded observation, first sticky uncertainty and stable cleanup cause. |
| `diagnostic_age_seconds`, `uncertainty_age_seconds`, `cleanup_diagnostic_age_seconds`, `start_age_seconds` | Ages of the corresponding SQL observations or original Start marker. |
| `desired_generation`, `delivered_generation`, `observed_generation` | Latest committed decision generation, relay delivery proof and activity SQL observation. |
| `relay_retries`, `live_owners`, `pending_rollbacks` | Bounded relay retry counter, live SQL owner count and positively recorded pending rollback count. |

Ages use SQL time and are clamped to 0–2,147,483,647 seconds. `age_seconds` is
the run age, and the oldest pending start age is measured from registration.
A missing observation has a `null` age. A blocked cleanup can show `cleanup_required`
with a `null` age if the blocked phase is the only evidence. `relay_retries`
saturates at 255. Generation and count fields are bounded signed 64-bit values.
An updated relay observation may clear `diagnostic_code` while the cleanup cause
and sticky uncertainty remain available. Use the existing trace and bounded trace
summary to inspect durable transitions and recorded work.

| Fixed code | How to interpret it |
| --- | --- |
| `lookup_unavailable`, `start_unavailable`, `wake_unavailable` | Check the worker and the original route. A transient lookup failure leaves reconciliation due. |
| `start_outcome_unproven`, `route_mismatch`, `chain_mismatch` | Start or ownership proof is insufficient or contradictory. Verify the original route and retain the SQL registration and evidence. |
| `coordinator_closed`, `coordinator_missing`, `workspace_unavailable` | Check the coordinator observation and workspace access. Unfinished work may need operator follow-up after owners drain. |
| `provider_outcome_unknown`, `tool_outcome_unknown`, `command_outcome_unknown`, `conversation_outcome_unknown`, `task_commit_unknown`, `snapshot_outcome_unknown`, `rollback_outcome_unknown` | Inspect the exact recorded effect and receipts before taking any further action. |
| `cleanup_required`, `cleanup_failed` | Inspect recorded writes, rollback results and snapshot evidence. These causes can remain visible after the relay's latest diagnostic changes. |

For blocked or uncertain work, preserve the SQL record, trace, usage and effect
receipts, and verify the actual provider or workspace outcome before deciding on
authorized follow-up. Avoid resubmitting as a new run to bypass that decision.
Automated uncertain-effect repair, hosted deployment, and Temporal server data-loss
recovery are outside this feature. SQL guards do not establish exactly-once
external effects or billing, globally atomic concurrent budget reservations, or
physical cancellation of an already-sent operation.

## Roll out or return new admissions to local

1. Quiesce every old API process with inline execution, every old standalone SQL
   worker and every old scaffold Temporal worker. Upgrade all API and worker
   binaries together. Mixed versions are unsupported because older processes
   lack the persisted ownership fences.
2. Keep new admissions local while starting upgraded processes. Startup installs
   the additive SQL tables and indexes under the schema gate. Check SQL readiness
   with the upgraded API. Existing runs without registrations remain local.
3. Start an upgraded dedicated worker on the intended route with the same SQL
   database and allowlisted workspace as the API. Verify the route and namespace
   retention. Set `TEAMSWARM_WORKFLOW_BACKEND=temporal` on the admission API when
   ready to send new runs to that worker. Check a new run's execution state and
   the pending and age counters in readiness.
4. To roll back new admissions, switch the API to `local` first. Keep compatible
   worker binaries on every original route until registered workflows, dispatch
   and wake intent, owners, finalizers and cleanup have drained, and uncertain
   items have been resolved with operator evidence. A parked approval may need
   an authorized decision. Keep the SQL registrations and additive schema.
   Never retag registered runs, drop registrations, or remove schema to hand
   work to older binaries.

## Verify with isolated fixtures

Run ordinary offline tests without connecting to services or downloading a test
server.

```bash
python -I scripts/verify_local.py -- -q -rs
```

Full verification also requires the combined backend and frontend checks, native
Temporal process tests, and SQLite and native PostgreSQL ownership and schema
tests. The native fixture's `plan` action checks local files and pins and prints
the command plan without opening sockets or starting processes.

```bash
python -I services/integration_tests/durable_process_fixture.py plan --tier all
```

After reviewing the plan and explicitly authorizing owned service startup, run
the approved tier. Both commands accept `all`, `temporal`, or `postgres`.

```bash
python -I services/integration_tests/durable_process_fixture.py run --tier all --authorize-owned-services
```

The supervisor requires prepared, trusted local binaries. It verifies the
pinned Temporal archive and CLI executable digests and the prepared PostgreSQL
17.12 binaries. The optional `--temporal-binary`, `--temporal-sha256` and
`--postgres-bin` arguments assert the prepared paths and executable digest
against the fixture's pins. The supervisor uses synthetic providers, private
temporary roots, loopback ports and generated PostgreSQL Unix-socket URLs. It
refuses inherited database, fixture and Temporal settings and never uses the
SDK's automatic server downloader. Record each native tier's actual result. An
unavailable or skipped tier leaves its verification incomplete.
