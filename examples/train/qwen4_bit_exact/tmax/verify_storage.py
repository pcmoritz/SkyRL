"""Check restart budgets using local fixtures without mounting storage or contacting S3."""

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch


def check():
    name = "tmax-capacity-test"
    base = "s3://fixture"
    env = {
        "TMAX_EXPERIMENT": name,
        "ANYSCALE_ARTIFACT_STORAGE": base,
        "TMAX_ARTIFACTS": f"{base}/{name}/wide-01",
        "RUN_DIR": f"/mnt/cluster_storage/tmax/{name}/wide-01",
        "W": f"/mnt/local_storage/{name}",
    }
    with patch.dict(os.environ, env):
        import storage16 as store
        import storage_guard16 as guard

    g = guard.G
    info = dict(disk=1030 * g, disk_floor=512 * g, shared=651 * g, shared_floor=512 * g)
    original = info.copy()
    guard.check_launch(dict(info, shared=992 * g), None)
    case = TestCase()
    with case.assertRaises(RuntimeError):
        guard.check_launch(info, None)
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td).resolve() / "checkpoints10" / "global_step_16"
        folder.mkdir(parents=True)
        sizes = {"shard": 457 * g}
        item = dict(step=16, path="checkpoints/global_step_16", sizes=sizes)
        with (
            patch.object(guard, "R", folder.parent.parent),
            patch.object(guard, "mounts"),
            patch.object(guard, "remote") as remote,
            patch.object(store, "aws", return_value=json.dumps([item])),
            patch.object(store, "local_ok", return_value=sizes) as inventory,
            patch.object(guard.Path, "stat", autospec=True) as stat,
        ):
            stat.return_value = SimpleNamespace(st_dev=1, st_mode=0, st_nlink=1, st_blocks=457 * g // 512)
            guard.check_launch(info, str(folder))
            remote.assert_called_once_with(item)
            assert info == original and not guard.medium("checkpoints10", info)
            for changes in (dict(shared=511 * g), dict(disk=511 * g), dict(disk=615 * g), dict(shared=534 * g)):
                with case.assertRaises(RuntimeError):
                    guard.check_launch(dict(info, **changes), str(folder))
            with case.assertRaises(RuntimeError):
                guard.check_launch(info, str(folder.parent / "global_step_15"))
            stat.return_value.st_blocks = 0
            with case.assertRaises(RuntimeError):
                guard.check_launch(info, str(folder))
            stat.return_value.st_blocks = 457 * g // 512
            stat.return_value.st_nlink = 2
            with case.assertRaises(RuntimeError):
                guard.check_launch(info, str(folder))
            stat.return_value.st_nlink = 1
            inventory.return_value = {}
            with case.assertRaises(RuntimeError):
                guard.check_launch(info, str(folder))
            inventory.return_value = sizes
            remote.side_effect = RuntimeError("changed inventory")
            with case.assertRaisesRegex(RuntimeError, "changed inventory"):
                guard.check_launch(info, str(folder))
    print("PASS staged recovery budget, absolute reserves, sparse files, links, missing or changed inventory")


if __name__ == "__main__":
    check()
