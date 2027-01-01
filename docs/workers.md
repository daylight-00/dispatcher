# Worker profiles and recovery

Use one pinned adapter and package version throughout a pool. Keep existing
pools on their current release. Start a fresh directory when changing the
runner, resource definitions or storage format. Workers older than 0.4 do not understand job drain. The default configuration keeps the original JSON snapshot format,
one subprocess per GPU and manual recovery of failures.

## Select work by available resources

```python
from pathlib import Path
import sys
from shardpool import Resources, Runner, Shard, cli

out = Path("/shared/project/output")
runner = Runner(
    {
        "prepare": Shard(120, resources=Resources("cpu", cpus=2, memory_mb=4096)),
        "render": Shard(
            600,
            after=("prepare",),
            resources=Resources(gpu_memory_mb=16000, labels=("fast",)),
        ),
    },
    lambda key, release: [sys.executable, "task.py", key],
    validate=lambda claim: (out / claim.shard).is_file(),
    retry_codes=(75,),
    max_retries=1,
)
if __name__ == "__main__":
    raise SystemExit(
        cli(
            "/shared/project/new-pool",
            {"run": runner},
            "adapter-release-v2",
            journal=True,
        )
    )
```

Register both keys together with `add demo run --all`. The queue rejects
missing parents and cycles. All parents in `after` must have successful
receipts in that campaign. Removing a pending parent leaves its children
ineligible. Use a cheap `ready` predicate for external dependencies. Keep
the pool open if the prerequisites may finish on another worker.

Run each command below inside its corresponding Slurm step.

```bash
python project_pool.py worker --cpu-slots 4 --cpus-per-slot 2 --memory-mb 4096
python project_pool.py worker --gpu-memory-mb 16000 --label fast --wait-for-work
```

A worker advertises one profile for all its slots. Repeat `--label` to
advertise several labels. Requests must fit every declared minimum and label.
Memory amounts are per slot. Set them to the usable share of the allocation.
Matching relies on the operator's declarations. Slurm enforces memory and
device limits. Give workers disjoint CPU and GPU sets. CPU mode hides CUDA
devices. Each CPU slot defaults to one core. Explicit CPU counts bind
children to disjoint logical CPUs within the worker affinity and set OMP,
MKL and OpenBLAS thread counts. Available slots are bounded by the Slurm CPU
counts when present. GPU workers inherit CPU affinity by default.

## Reuse a process

Pass `resident=Resident((sys.executable, "server.py"), timeout=180,
batch_size=4)` to a runner. Its existing command callback now builds a
JSON-compatible argument list per task. The resident process receives those
lists as data. Example server for a runner returning `[key]` per task

```python
from pathlib import Path
from shardpool import serve


# Initialize reusable resources once here.
def handle(commands):
    return [0 if Path(key).is_file() else 1 for (key,) in commands]


serve(handle)
```

A slot handles one batch at a time. The scheduler fills free slots first,
then groups compatible tasks within one campaign and cache key. Batches may
be smaller than requested. Size each shard's minimum remaining seconds for
the longest allowed batch including startup. Each shard still consumes its
own named capacity. A different campaign, release, runner or cache key
starts a fresh process. Idle workers may retain initialized resources.

Each stdin line is a JSON object with parallel arrays `attempts` and
`commands`. Write exactly one newline-terminated JSON object to stdout with
the same ordered `attempts` and one integer in `codes` (0–255) per attempt.
Send diagnostics to stderr. Attempt logs point to the shared resident log.
The maximum reply is 64 KiB and the maximum batch size is 256. The timeout
is in seconds per request, including startup for the first request.
The worker wakes on pipe activity. `--poll` sets the regular polling interval
in seconds, default 1. Resident handlers must leave no work running after a
reply and must exit on EOF. An invalid reply, lost process or timeout fails
the batch with 125. Launch errors use 127.

## Validation, retries and audit

An optional pure `validate(claim)` checks durable output after a zero exit
and outside the shared queue lock. Return exactly `True` for valid output.
A false result or exception blocks the campaign even if exit code 1 is
retryable. Use stable output identifiers and validate contents or checksums
when file existence alone is insufficient.

Both runner types accept `retry_codes` and `max_retries`. Defaults disable
automatic retries. Only opt in for idempotent work. Matching exit codes
immediately re-enter the pending set until the limit is reached. `retrying`
is a subset of pending. The manual `retry NAME` clears terminal failures.
Lease recovery separately requires proof that the previous owner exited.

```bash
python project_pool.py audit demo
python project_pool.py audit demo --quarantine
python project_pool.py accounting
python project_pool.py accounting --allocations allocation-seconds.json
```

Audit requires a validator and exits 1 on invalid output. The owner can
quarantine invalid receipts whose attempt IDs still match. Files stay
intact. No task is launched by audit. Drain the affected work before
repairing dependencies. Quarantine does not retroactively invalidate
already running or completed descendants.

Accounting uses a fixed prefix of the event log. It reports observed
claim-to-completion seconds by campaign and job. Each batch splits the slot
duration equally among its members. CPU-seconds cover explicitly assigned
cores. Interrupted attempts have an unknown end time and are counted
separately. Open attempts and crashes between a state change and event
publication may leave incomplete accounting. Use Slurm for billing.

The optional JSON map supplies total allocated GPU-seconds per job,
for example `{"12345": 14400}` for four GPUs held for an hour. The difference
from attributed seconds includes waits, other workloads and missing events.
A negative difference indicates inconsistent inputs or measurements.

## Completion journal

Set `journal=True` in `cli` or the `Queue` constructor on every participant
before initialization. This choice is part of the pool version. Keep the
shared runtime writable by all trusted workers, including the receipt file.

Each transaction appends receipt changes to `runtime/receipts.jsonl` under
the pool gate and syncs them. Atomic replacement of `runtime/state.json`
commits the offset and SHA-256 along with active and failed claims.
Readers replay committed changes and cache the prefix. A subsequent
publisher overwrites a tail left by an interrupted commit. A fresh reader
verifies the complete committed prefix. Never edit, rotate or truncate this
file. Back up the entire pool at rest. The event log serves reporting only.

For a reproducible comparison see [the queue benchmark](performance.md).


## Local batching

For many short, independent tasks, enable a bounded queue per supervisor.

```bash
python project_pool.py worker --local-batch 4 --scratch-dir /tmp
python project_pool.py worker --cpu-slots 2 --local-batch 8
```

The default depth is zero and keeps direct dispatch. A positive depth
(1 to 256) caps the number of execution groups per slot in one reservation.
A resident runner may pack several tasks into one group. With two slots,
depth four and a resident batch size of three, the upper bound is 24 claims.
The shared pool still enforces global capacities, cache gates, eligibility,
resource labels and parent completion. Held capacity includes queued groups.
Large depths increase both the replay window and time to redistribute work.

The supervisor keeps the local queue in memory. It creates private scratch
under `--scratch-dir`, `SLURM_TMPDIR` or `/tmp`, in that order. Children
receive the directory in `SHARDPOOL_SCRATCH`. Use it for disposable working
data. The supervisor records the local manifest, collects attempt logs
and publishes one ZIP under `runtime/logs` per completed reservation.
Look up `log_archive` in completion events. Resident stderr stays in its
shared startup log. Private scratch is removed on normal worker exit.
Adapters must publish durable shared outputs before returning success.
Only diagnostic logs are copied automatically.

Local scheduling fills each slot from its own queue. Before advancing,
the worker checks time remaining, stop signals, drain, pause and withdrawal.
A changed priority takes effect at the next reservation. A failure stops
new local launches in that reservation. Running groups finish and unstarted
claims return to the shared pool without consuming a retry. The worker
commits completed receipts and returns in a single state update. Other
workers can claim returned tasks on their next poll. A return event closes
the lease without charging execution time. Local execution seconds cover
launch through detection of completion, divided equally within a resident
batch. Accounting excludes local queue wait time.

A hard kill can leave the full reservation outstanding, including tasks
that already published output. Make commands idempotent and validate
existing results on restart. Use direct dispatch for long tasks, highly
variable durations or tight inter-task dependencies. Keep the authoritative
pool and published outputs on shared storage.

## Lease recovery

A worker reconciles stale attempts during reservation. The owner can run
`python project_pool.py recover` from a host with accounting access to
reconcile without claiming any work. It reports interrupted keys and the
remaining busy count. A local inherited lease continues to protect a live
child. For a different node, the worker reads terminal states from
`sacct`. When that command fails, a bounded `scontrol` query can confirm
an exact, terminal job record. An empty accounting result, an ambiguous
record, a missing job or a nonterminal state keeps the lease intact.
A newer Slurm restart of the same job also fences the earlier run.
The pool assumes one Slurm cluster and unique job IDs within its lifetime.
Do not clear live leases manually.
