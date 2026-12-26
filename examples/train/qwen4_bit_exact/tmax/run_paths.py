"""Keep retention and cleanup confined to one named experiment."""

import os
import re
from pathlib import Path
from urllib.parse import urlparse


def validate_paths(run, worker, artifacts):
    name = os.environ["TMAX_EXPERIMENT"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]+", name):
        raise ValueError("Invalid experiment name")
    if run != Path("/mnt/cluster_storage/tmax") / name / "wide-01" or run.resolve() != run:
        raise ValueError("Unexpected cluster storage path")
    if worker != Path("/mnt/local_storage") / name or worker.resolve() != worker:
        raise ValueError("Unexpected worker path")
    base = os.environ["ANYSCALE_ARTIFACT_STORAGE"].rstrip("/")
    if not urlparse(base).netloc or not base.startswith("s3://") or artifacts != f"{base}/{name}/wide-01":
        raise ValueError("Unexpected artifact storage path")
