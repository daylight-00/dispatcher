# dispatcher

`shardpool` schedules tasks across active Slurm allocations. Each visible GPU runs one task by default. [CPU slots, resource filters, resident batches and completion journals](docs/workers.md) are opt-in. Workers claim tasks from a shared filesystem as GPUs become available. The pool owner can add, withdraw, restore or reprioritize work without restarting workers.

The package uses only the Python standard library. It requires Linux, Python 3.11+ and a shared filesystem with atomic directory rename. Each GPU worker uses the GPUs visible on its node through `CUDA_VISIBLE_DEVICES`. Remote recovery requires terminal evidence from Slurm. See [lease recovery](docs/workers.md#lease-recovery).

## Connect a project

Install with `python -m pip install .` from this checkout. Define the allowed commands in your own project. In this example the project supplies `process.py` and `audit.py`. Each command should validate existing output and be safe to repeat after interruption. A shard is one invocation of a command. Its `seconds` value sets the minimum time that must remain in the allocation to start it.

```python
# project_pool.py
from pathlib import Path
import sys
from shardpool import Runner, Shard, cli

here = Path(__file__).resolve().parent
runners = {
    "process": Runner(
        {f"part-{n}": Shard(seconds=900) for n in range(6)},
        lambda key, release: [sys.executable, str(here / "process.py"), key],
    ),
    "audit": Runner(
        {"control": Shard(seconds=300)},
        lambda key, release: [sys.executable, str(here / "audit.py"), key],
    ),
}
if __name__ == "__main__":
    raise SystemExit(cli(here / "pool", runners, "pinned-project-release-1"))
```

Pin the package and adapter code before launch. Use a version derived from the code, input and runtime identifiers. The owner initializes a fresh directory once and grants collaborators read access to the catalog and inherited write access to runtime only. All participants must trust each other with the writable state and use their own Slurm allocations.

```bash
python project_pool.py init
python project_pool.py add round1 process --keys part-0 part-1 part-2 --priority 2
# Inside each allocated batch job
python project_pool.py worker
# From a second terminal while the workers run
python project_pool.py add urgent audit --all --priority 0
python project_pool.py add round2 process --keys part-3 part-4 part-5 --priority 3
python project_pool.py pause round2
python project_pool.py priority round2 1
python project_pool.py resume round2
python project_pool.py status
python project_pool.py history
```

### Keep an allocation open between campaigns

To start with an empty pool or leave gaps between campaigns, run
`python project_pool.py worker --wait-for-work` inside the allocated job.
Add campaigns from another terminal as usual. An idle worker checks the pool
after one second, then two, then every four seconds. Running tasks and cache
waits keep the normal polling interval. Idle time counts against the allocation.

If a task fails to launch or exits unsuccessfully, the worker records the
failure and stays available for other campaigns. Only explicitly listed exit codes can trigger a bounded automatic retry.
The worker exits with status 1 if it observed any terminal failure, even
if a later manual retry succeeded.

The worker stops taking work on `drain`, SIGUSR1, SIGTERM or the Slurm deadline.
Use `python project_pool.py drain` to finish active claims and release the
allocation early when the worker is the last step of the batch script.

### Change idle waiting for one Slurm job

The pool owner can override the startup flag before or during an allocation.
Use the numeric `SLURM_JOB_ID` shared by its workers.

```bash
python project_pool.py wait 12345 on       # Stay available when idle
python project_pool.py wait 12345 off      # Exit when no eligible work remains
python project_pool.py wait 12345 default  # Restore the startup flag
python project_pool.py wait 12345          # Show the stored override
```

Workers check the override when idle, including after their last active task.
Allow up to one idle polling interval for changes. Turning waiting off leaves
running and eligible tasks alone. An exited worker cannot be revived.
Drain requests, signals and the allocation deadline take precedence.

Overrides are independent of the campaign catalog and survive a requeue of
the same job ID. Clear them with `default` when done. New pools initialize an
owner-controlled `wait.json` table. Give workers inherited read access,
including to future replacements. Keeping this path present avoids stale
negative lookups on NFS. Existing pools using `wait/<job>.json` keep that
layout and may see delays on the first change. Keep all workers and
management commands on the same release.

Use `drain --job 12345` to stop new claims for one allocation even when
work is eligible. Running processes finish. Locally queued groups are returned. Use `undrain --job 12345` to
clear the restriction. Global drain takes precedence and leaves the
per-job list intact. Check `draining_jobs` in `status`.

### Run short tasks in local batches

```bash
python project_pool.py worker --local-batch 4 --scratch-dir /tmp
```

Each free slot leases up to four execution groups from the shared pool.
The supervisor schedules them locally and commits the results together.
Use idempotent tasks with durable shared output. Start with a small depth
to limit replay after interruption. See [local batching](docs/workers.md#local-batching)
for scratch storage, log archives and handover behavior.

## Modify a live queue

The owner can withdraw selected IDs or an entire campaign. These commands take effect at the next reservation. A claim already reserved on a GPU finishes normally. Workers leave completed outputs, cache files, logs and failure records in place.

```bash
python project_pool.py remove round1 --keys part-1 part-3
python project_pool.py restore round1 --keys part-1
python project_pool.py remove round2
python project_pool.py restore round2
python project_pool.py status
python project_pool.py history
```

Both commands also accept `--file ids.txt` with one shard ID per line. Omitting the selector or specifying `--all` targets the entire campaign. A malformed request rejects the whole change. Repeating the same operation has no effect. A withdrawn ID stays reserved to its original campaign. Use `restore` for the same work and a new ID for changed inputs.

- `removed_keys` lists the scheduling exclusions. `removed` counts excluded keys without an active or terminal record. The counts for pending, removed, busy, done and failed sum to the original campaign size.
- If a withdrawn task loses its lease, it stays out of rotation. Restoring a completed task never runs it again. Withdrawing a failed ID unblocks its siblings. Restoring the failed ID reinstates its failure until `retry`.
- Pause, release approval and global drain remain independent of removal. Use `pause` to put all work in a campaign on temporary hold.

### Adjust the concurrency of a named resource

By default each nonempty `exclusive` key has one slot across all campaigns and
workers. A pool owner may increase the capacity of a key that represents
interchangeable slots, such as a group of independent compute tasks. Keep the
default for keys protecting a single writer, file, or device.

```bash
python project_pool.py capacity 4 lane0 lane1 lane2
python project_pool.py status
python project_pool.py capacity 1 lane0 lane1 lane2
```

The first command allows four simultaneous claims **per named key**. The last
command restores the default. The Python equivalent for a single update is
`queue.set_capacities({"lane0": 4, "lane1": 4, "lane2": 4})`. Every key must
already occur in a registered campaign. Limits are checked and recorded in one
owner transaction. The policy applies at reservation time and leaves the
campaign digest and completed tasks intact. Lowering a limit lets current tasks
finish. Any still-running worker from the previous release continues to use its
one-slot rule. Updated workers count claims from both versions. The per-key
capacity is independent of cache publication, readiness and Slurm allocations.

### Supply parameters after worker startup

Install a `ParameterizedRunner` before starting the pool. It accepts new shard IDs and data through the catalog. The project supplies a validator and a fixed command builder. Here a worker can receive new batch sizes while running.

```python
from shardpool import ParameterizedRunner


def resolve(key, params):
    if set(params) != {"size"} or type(params["size"]) is not int:
        raise ValueError("Expected an integer size")
    if not 1 <= params["size"] <= 4096:
        raise ValueError("Size outside the supported range")
    return Shard(seconds=900)


def process(key, params, release):
    return [
        sys.executable,
        str(here / "process.py"),
        key,
        "--size",
        str(params["size"]),
    ]


# Include this entry in runners before calling cli on the controller and workers.
runners["batch"] = ParameterizedRunner(resolve, process)
```

```bash
printf '%s\n' '{"b1":{"size":32},"b2":{"size":64}}' > batches.json
python project_pool.py add urgent batch --manifest batches.json --priority 0
python project_pool.py remove urgent --keys b2
python project_pool.py restore urgent --keys b2
```

The Python equivalent is `queue.manage("add", "urgent", runner="batch", records={"b1": {"size": 32}}, priority=0)`. A manifest maps unique IDs to JSON objects. The queue snapshots the records and resolved resources into the immutable campaign digest. Editing the source file later cannot change pending work. The optional `ready(key, params)` callback runs under the reservation mutex. Keep both `ready` and `resolve` cheap and deterministic.

Keep credentials out of manifests. Validate every input field in the project and supply the executable and argument structure in code. Changes to runner code or the set of runner types require a new pinned deployment. Use the same release across all participants. An existing fixed runner can still add IDs from its registered set or use its `resolve(key)` callback. An exited allocation needs a new worker.

## Grouping input checks

For shards with identical prerequisites, set the same optional
`Shard(900, ready_key="batch-1")`. Within a single reservation the queue calls
`Runner.ready(shard_id)` once for the first eligible member of each group per
runner. It checks again on the next reservation so newly published inputs
can immediately unlock work. Leave the key empty for per-shard checks. Group
only tasks whose entire readiness condition is identical, and validate the
actual inputs again in each child. Cache ownership remains independent.

## Sharing a cache across allocations

Give every consumer of one immutable artifact the same `cache_key`. The key is
part of the pinned shard definition. Include the source, preprocessing version,
input selection and any other settings that change the result. Keep
task-specific outputs and mutable checksum files outside the shared directory.

```python
from shardpool import Shard, digest

key = digest(["index-v2", source_sha256, partition_id])
task = Shard(seconds=900, cache_key=key)
```

In the launched Python child, build and validate the cache inside the supplied
directory. Close all writers before returning. Validate the published content
against the expected identity when opening it.

```python
from shardpool import shared_cache


def build(stage):
    write_index(stage / "index.bin")
    validate_index(stage / "index.bin")


folder = shared_cache(build)
validate_index(folder / "index.bin")
process(folder / "index.bin")
```

Within one pool, the first claim for a cold key owns creation across runners
and campaigns. Other workers can claim unrelated keys or wait for publication
while their time budget allows. The helper writes in a unique staging directory
and publishes the whole directory by atomic rename with a reserved `.ready`
marker. Readers can start while the first task is still running. Use
`exclusive` for a resource that must remain serialized for the entire task.

The dispatcher passes `SHARDPOOL_CACHE_DIR` to keyed children. A successful exit
without publication fails the claim. A failed build follows the usual campaign
retry policy. After interruption, lease recovery allows another writer.
Abandoned staging directories are ignored. Keep published files immutable
throughout the pool lifetime. Start a fresh pool when adding cache keys to
previously unkeyed shards. Existing catalog definitions retain their hashes.

## Behaviour

- Each campaign has an immutable task list and SHA-256 digest. Add another named campaign for more shards. Each runner/key pair is unique within the pool. A key file has one ID per line. The optional runner resolve callback can admit new IDs at runtime. Use content-addressed IDs and validate immutable inputs in the child. Never accept arbitrary commands from the catalog.
- Workers read the catalog at each reservation under the same directory-rename mutex as the controller. Lower priority numbers run first. Ties use insertion order. In-flight claims finish before their GPU takes another task. The optional ready callback must be cheap, deterministic and free of side effects. Shared nonempty exclusive keys serialize work across campaigns by default.
- Gated runners stay held until the owner calls `authorize NAME SHA256`. Pause is independent. The adapter must verify that release digest against its own evidence before any protected data access. The token is a public record of authorization.
- Terminal failure blocks subsequent claims for that campaign. Other campaigns continue. Use `retry NAME` after reviewing logs. It clears failed entries only. Interrupted claims are retried after local process leases close or remote Slurm accounting confirms termination. Missing accounting leaves ownership intact. Terminal state survives the last worker exiting. Check events.jsonl and attempt logs in runtime. Side effects must be safe to repeat if a node dies after output publication and before completion.
- `drain` stops new claims globally and `undrain` reopens the pool. Send SIGUSR1 to the batch supervisor to drain one worker. Use exec in the batch script. Tasks must fit the remaining time indicated by SLURM_JOB_END_TIME. Set conservative per-shard minimums including a signal margin. GPU workers honour CUDA_VISIBLE_DEVICES. By default it exits when no running or eligible work remains. Adding a campaign does not submit a job or wake an exited allocation.
- Requires coherent reads, atomic same-filesystem directory rename, local flock inheritance and a common writable runtime directory. Retain lease files for recovery. If an owner process dies during a cross-node control transaction outside Slurm, inspect the gate owner and confirm termination before manual recovery. Never remove a live gate. Use this queue only among trusted participants.

## Shared storage

Workers back off while waiting for the directory lock. A stale NFS handle during an owner probe triggers a fresh attempt to acquire the lock. The worker requires evidence of termination before reclaiming a lease. It times out after 180 seconds of contention if ownership remains unresolved.

To limit metadata traffic, stage immutable code and inputs in private node-local scratch and verify them against the same release on each worker. Keep the catalog, runtime, leases and shared cache on the same shared filesystem for every participant. Publish outputs before reporting success. If the shared filesystem becomes unavailable, stop new claims until the original pool can be read and reconciled.

## Runtime privacy

Pool state and event logs record local usernames, hostnames, job IDs and process IDs. Child logs can contain input paths or application output. Keep pool directories on private storage outside source control. The package runs commands locally and does not upload logs.

## Tests

Run `python -m unittest discover -s tests -v` from this checkout. The suite uses synthetic subprocesses, concurrent claimers, inherited descriptors and mocked Slurm accounting. It never submits a job.

## License

[MIT License](LICENSE) · Copyright (c) 2026 David Hyunyoo Jang
