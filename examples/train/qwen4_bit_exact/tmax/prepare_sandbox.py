"""Create the worker policy from a completed audit and trusted, pre-staged assets."""

import hashlib
import json
from pathlib import Path

from sandbox_audit import TASK


def write_policy(audit, bundle):
    rows = audit["tasks"]
    if (
        not rows
        or len(rows) != audit["count"]
        or any(not TASK.fullmatch(k) or row["task"] != k for k, row in rows.items())
    ):
        raise ValueError("Incomplete task inventory")
    assets = {k: row["assets"] for k, row in rows.items() if row["assets"]}
    required = {"session-jail"}
    for names in assets.values():
        for label in names:
            if label not in ("asr", "jq", "pandas"):
                raise ValueError(label)
            required.add(label + ".tar")
    hashes = {}
    for key in sorted(required):
        path = bundle / key
        if path.is_symlink() or not path.is_file():
            raise ValueError(key)
        with path.open("rb") as f:
            hashes[key] = hashlib.file_digest(f, "sha256").hexdigest()
    policy = dict(
        sha256=hashes,
        allow_public=sorted(k for k, row in rows.items() if row["allow_internet"]),
        assets=assets,
        reset_for_grader=sorted(k for k, row in rows.items() if row["reset_for_grader"]),
        hold={k: row["hold"] for k, row in rows.items() if row["hold"]},
    )
    with (bundle / "policy.json").open("x") as f:
        json.dump(policy, f, indent=1, sort_keys=True)
    return policy


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    policy = write_policy(json.loads(args.audit.read_bytes()), args.bundle)
    print("staged", len(policy["sha256"]), "artifacts,", len(policy["hold"]), "tasks on hold")
