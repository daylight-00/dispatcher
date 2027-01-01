# Dispatch cost

From the repository root on a Linux host with free tmpfs space, run

```bash
python3 -m benchmarks.dispatch --directory /dev/shm --size 1000 21736 50000
```

The benchmark creates and deletes its own pool. It seeds 90% of the keys
with synthetic receipts and warms the reader before timing five rounds.
Each round claims one or four slots and completes all claims. The grouped
case calls `complete_many` once per round. The table gives the median wall
time in milliseconds per shard in a local x86-64 CPython 3.12.3 run
with the 0.4 implementation.

| Keys | One slot, snapshot | One slot, journal | Four slots, snapshot | Four slots, journal | Four slots, grouped journal |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 16.07 | 2.01 | 10.16 | 1.31 | 0.63 |
| 21,736 | 329.43 | 15.24 | 142.64 | 8.00 | 4.14 |
| 50,000 | 555.38 | 42.45 | 358.34 | 22.63 | 9.85 |

These measurements include the gate, queue operations and event logging.
They exclude subprocess startup, task execution, shared storage latency
and competing supervisors. A cold reader replays the full journal. Warm
operations still scan task and receipt metadata. Check representative
contention and shared filesystem behavior before choosing batch sizes.

## Shared storage and local batches

Two NFSv4 installations ran the same synthetic CPU worker with a shared
journal, one slot, resident groups of four tasks and 48 tasks left in a
21,736-key pool. Times below are milliseconds per task from worker start
to exit, including process startup and log publication. Pool setup was
excluded. Each configuration ran twice, in reverse order on the second
pass. The entries are means. The two revisions were 4e0a4a7 and 77ef6d6.

| Site | Previous direct | Incremental direct | Incremental, local depth 4 |
| --- | ---: | ---: | ---: |
| A | 180.01 | 131.35 | 30.73 |
| B | 54.79 | 33.63 | 10.47 |

Local depth four reserved up to 16 tasks at a time. The shared journal
remained authoritative. The task handler only recorded keys and scratch
paths. These results describe dispatch overhead for very short tasks.
Shared storage load varied and the sample is small. For real workloads,
measure worker utilization and time to redistribute pending work as well.

## Implementation choice

A separate in-memory comparison used 19,562 synthetic receipts in a
3,579,878-byte compact JSON object. We decoded and re-encoded the full
object nine times. Median time was 71.1 ms for Python's standard JSON
codec with sorted keys and 33.6 ms for Rust 1.100.1 release mode with
serde_json 1.0.154 and a dynamic Value. The Rust test used the default
sorted object map. It excluded file I/O, locking, task selection, Python
callbacks and process startup.

The codec comparison supports a potential native serialization improvement.
It does not measure an entire scheduler written in Rust. The journal avoids
repeated serialization of completed receipts while preserving the Python
adapter API and standard-library deployment. Profile remaining costs on
shared storage before adding a native dependency.
