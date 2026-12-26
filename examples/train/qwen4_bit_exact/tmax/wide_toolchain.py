"""Probe the toolchain from a clean sandbox. Never mount host folders in a guest."""

import hashlib
import json
import re
from functools import lru_cache
import os
from pathlib import Path

ROOT = Path(os.environ["W"]) / "restore"
CACHE = Path(os.environ["RUN_DIR"]) / "verified"
CACHE.mkdir(parents=True, exist_ok=True)
SDK = ROOT / "work/guest-sdk.tar"
INFO = json.loads(SDK.with_suffix(".json").read_text())


@lru_cache(maxsize=1)
def sdk():
    b = SDK.read_bytes()
    if hashlib.sha256(b).hexdigest() != INFO["sha256"]:
        raise RuntimeError("guest SDK digest mismatch")
    return b


def apply_sdk(box):
    box.call(
        "cd / && tar --no-same-owner --skip-old-files -xf -",
        stdin=sdk(),
        check=True,
        timeout=30,
    )


def cached(name):
    old = ROOT / "work/preflight" / (name + ".json")
    return old if old.is_file() else CACHE / (name + ".json")


def setup_runtime(box):
    p = cached(box.name)
    if not p.exists():
        return
    result = json.loads(p.read_text())
    if result["state"] == "repair":
        assert result["sdk"] == INFO["sha256"]
        apply_sdk(box)


def probe(box):
    setup = ((ROOT / "data/tasks") / box.name / "setup.sh").read_text(errors="replace")
    if not re.search(r"(?<![\w-])(?:gcc|g\+\+|build-essential|clang|rustc|cargo)(?![\w-])", setup):
        return {"state": "ok", "check": "shell"}
    command = """printf '#include <stdio.h>\nint main(void){puts("tmax-ok");return 0;}\n' | cc -x c - -o /tmp/tmax-check && /tmp/tmax-check"""
    ret, detail = box.call(command, timeout=20)
    if ret == 0 and detail.endswith("tmax-ok"):
        return {"state": "ok", "check": "cc"}
    result = dict(state="incompatible", check="cc", error=detail[:240])
    status, version = box.call("dpkg-query -W -f='${Version}' libc6")
    if status == 0 and version == INFO["libc6-dev:amd64"] and ("No such file" in detail or "cannot find" in detail):
        apply_sdk(box)
        ret, msg = box.call(command, timeout=20)
        if ret == 0 and msg.endswith("tmax-ok"):
            result.update(state="repair", sdk=INFO["sha256"])
        else:
            result["after"] = msg[:200]
    return result
