"""One homogeneous slot profile per worker. Slurm owns the allocation."""

import os
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class Resources:
    kind: str = "gpu"
    cpus: int = 0
    memory_mb: int = 0
    gpu_memory_mb: int = 0
    labels: tuple[str, ...] = ()

    def __post_init__(self):
        if self.kind not in ("gpu", "cpu") or self.kind == "cpu" and self.gpu_memory_mb:
            raise ValueError("Expected GPU or CPU resources")
        if any(
            type(n) is not int or n < 0
            for n in (self.cpus, self.memory_mb, self.gpu_memory_mb)
        ):
            raise ValueError("Expected nonnegative resource amounts")
        if (
            not isinstance(self.labels, tuple)
            or any(
                not isinstance(label, str) or not label.strip() for label in self.labels
            )
            or len(set(self.labels)) != len(self.labels)
        ):
            raise ValueError("Expected distinct nonempty labels")

    def accepts(self, request):
        return (
            self.kind == request.kind
            and self.cpus >= request.cpus
            and self.memory_mb >= request.memory_mb
            and self.gpu_memory_mb >= request.gpu_memory_mb
            and all(tag in self.labels for tag in request.labels)
        )


def bindings(devices, resources):
    n = resources.cpus
    if not n:
        if resources.kind == "cpu":
            raise ValueError("CPU workers require at least one CPU per slot")
        return {}
    available = sorted(os.sched_getaffinity(0))
    limit = min(
        len(available),
        *(
            int(os.getenv(key, len(available)))
            for key in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE")
        ),
    )
    if len(devices) * n > limit:
        raise ValueError("Slot CPU request exceeds affinity or Slurm CPU count")
    return {device: available[i * n : (i + 1) * n] for i, device in enumerate(devices)}


def bind(command, cpus, env):
    if not cpus:
        return command
    env.update(
        dict.fromkeys(
            ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"),
            str(len(cpus)),
        )
    )
    # Set the child's affinity before exec without preexec_fn in a threaded parent.
    return [
        sys.executable,
        "-I",
        "-S",
        "-c",
        "import os,sys; os.sched_setaffinity(0, map(int,sys.argv[1].split(','))); os.execvp(sys.argv[2],sys.argv[2:])",
        ",".join(map(str, cpus)),
        *command,
    ]


DEFAULT_GPU = Resources()
