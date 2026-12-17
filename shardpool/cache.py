"""Publish one complete directory per immutable cache key on a shared filesystem."""

import errno
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def cache_ready(path: Path) -> bool:
    return (path / ".ready").is_file()


def shared_cache(build) -> Path:
    """Build in private staging on a miss. The returned directory is read-only by contract."""
    path = Path(os.environ["SHARDPOOL_CACHE_DIR"])
    if cache_ready(path):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    # A separate child directory inherits the pool ACL. TemporaryDirectory
    # itself is owner-only and must never be the published directory.
    with TemporaryDirectory(dir=path.parent, prefix=".building-") as scratch:
        stage = Path(scratch) / "data"
        stage.mkdir()
        build(stage)
        if not any(stage.iterdir()):
            raise ValueError("Cache builder produced no files")
        (stage / ".ready").touch(exist_ok=False)
        try:
            stage.rename(path)
        except OSError as exc:
            # A stale process cannot overwrite a complete, nonempty directory.
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not cache_ready(
                path
            ):
                raise
    return path
