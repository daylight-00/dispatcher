# dispatcher

A standard-library Python package for scheduling one-GPU shards across finite Slurm allocations on a shared filesystem. Python 3.11+ and Linux are required.

## Connect a project

Keep this checkout and your project separate. Put this checkout on PYTHONPATH or install it with `pip install .`. Define permitted tasks in the project. This small example assumes the project provides a script that validates output and resumes idempotently.

```python
# project_pool.py
from pathlib import Path
import sys
from shardpool import Runner, Shard, cli

here = Path(__file__).resolve().parent
runners = {
    "train": Runner(
        {f"fold-{n}": Shard(seconds=900) for n in range(6)},
        lambda key, release: [sys.executable, str(here / "train.py"), key],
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
python project_pool.py add round1 train --keys fold-0 fold-1 fold-2 --priority 2
# Inside each allocated batch job
python project_pool.py worker
# From a second terminal while the workers run
python project_pool.py add urgent audit --all --priority 0
python project_pool.py add round2 train --keys fold-3 fold-4 fold-5 --priority 3
python project_pool.py pause round2
python project_pool.py priority round2 1
python project_pool.py resume round2
python project_pool.py status
python project_pool.py history
```

## Behaviour

- Each campaign has an immutable task list and SHA-256 digest. Add another named campaign for more shards. Each runner/key pair is unique within the pool. A key file has one ID per line. The optional runner resolve callback can admit new IDs at runtime. Use content-addressed IDs and validate immutable inputs in the child. Never accept arbitrary commands from the catalog.
- Workers read the catalog at each reservation under the same directory-rename mutex as the controller. Lower priority numbers run first. Ties use insertion order. In-flight claims finish before their GPU takes another task. The optional ready callback must be cheap, deterministic and free of side effects. Shared nonempty exclusive keys serialize work even across campaigns.
- Gated runners stay held until the owner calls `authorize NAME SHA256`. Pause is independent. The adapter must verify that release digest against its own evidence before any protected data access. The token is public provenance, not a secret.
- Failure blocks subsequent claims for that campaign. Other campaigns continue. Use `retry NAME` after reviewing logs. It clears failed entries only. Interrupted claims are retried after local process leases close or remote Slurm accounting confirms termination. Missing accounting leaves ownership intact. Terminal state survives the last worker exiting. Check events.jsonl and attempt logs in runtime. Side effects must be safe to repeat if a node dies after output publication and before completion.
- `drain` stops new claims globally and `undrain` reopens the pool. Send SIGUSR1 to the batch supervisor to drain one worker. Use exec in the batch script. Tasks must fit the remaining time indicated by SLURM_JOB_END_TIME. Set conservative per-shard minimums including a signal margin. The worker honours CUDA_VISIBLE_DEVICES. It exits when no running or eligible work remains. Adding a campaign does not submit a job or wake an exited allocation.
- Requires coherent reads, atomic same-filesystem directory rename, local flock inheritance and a common writable runtime directory. Retain lease files for recovery. If an owner process dies during a cross-node control transaction outside Slurm, inspect the gate owner and confirm termination before manual recovery. Never remove a live gate. This is a cooperative queue, not an isolation boundary for untrusted tenants.

Run `python -m unittest discover -s tests -v` from this checkout. The suite uses synthetic subprocesses, concurrent claimers, inherited descriptors and mocked Slurm accounting. It never submits a job.
