# dispatcher

`shardpool` schedules one task per GPU across active Slurm allocations. Workers claim tasks from a shared filesystem as GPUs become available. The pool owner can add, pause or reprioritize work without restarting workers.

The package uses only the Python standard library. It requires Linux, Python 3.11+ and a shared filesystem with atomic directory rename. Each worker uses the GPUs visible on its node through `CUDA_VISIBLE_DEVICES`. Remote recovery uses `sacct` when Slurm accounting is available.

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
- Workers read the catalog at each reservation under the same directory-rename mutex as the controller. Lower priority numbers run first. Ties use insertion order. In-flight claims finish before their GPU takes another task. The optional ready callback must be cheap, deterministic and free of side effects. Shared nonempty exclusive keys serialize work even across campaigns.
- Gated runners stay held until the owner calls `authorize NAME SHA256`. Pause is independent. The adapter must verify that release digest against its own evidence before any protected data access. The token is a public record of authorization.
- Failure blocks subsequent claims for that campaign. Other campaigns continue. Use `retry NAME` after reviewing logs. It clears failed entries only. Interrupted claims are retried after local process leases close or remote Slurm accounting confirms termination. Missing accounting leaves ownership intact. Terminal state survives the last worker exiting. Check events.jsonl and attempt logs in runtime. Side effects must be safe to repeat if a node dies after output publication and before completion.
- `drain` stops new claims globally and `undrain` reopens the pool. Send SIGUSR1 to the batch supervisor to drain one worker. Use exec in the batch script. Tasks must fit the remaining time indicated by SLURM_JOB_END_TIME. Set conservative per-shard minimums including a signal margin. The worker honours CUDA_VISIBLE_DEVICES. It exits when no running or eligible work remains. Adding a campaign does not submit a job or wake an exited allocation.
- Requires coherent reads, atomic same-filesystem directory rename, local flock inheritance and a common writable runtime directory. Retain lease files for recovery. If an owner process dies during a cross-node control transaction outside Slurm, inspect the gate owner and confirm termination before manual recovery. Never remove a live gate. Use this queue only among trusted participants.

## Runtime privacy

Pool state and event logs record local usernames, hostnames, job IDs and process IDs. Child logs can contain input paths or application output. Keep pool directories on private storage outside source control. The package runs commands locally and does not upload logs.

## Tests

Run `python -m unittest discover -s tests -v` from this checkout. The suite uses synthetic subprocesses, concurrent claimers, inherited descriptors and mocked Slurm accounting. It never submits a job.

## License

[MIT License](LICENSE) · Copyright (c) 2026 David Hyunyoo Jang
