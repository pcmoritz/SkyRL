"""Load checked offline inputs before starting each private training session."""

import hashlib
import json
import os
import threading
from pathlib import Path
from functools import lru_cache

from private_session import PrivateSession

base = Path(os.environ["TMAX_TRAIN_BUNDLE"])
config = json.loads((base / "policy.json").read_bytes())
slots = threading.Semaphore(3)
binary = base / "session-jail"


@lru_cache(maxsize=5)
def checked(name):
    if name not in ("session-jail", "pandas.tar", "asr.tar", "jq.tar"):
        raise ValueError("unknown task dependency")
    content = (base / name).read_bytes()
    if hashlib.sha256(content).hexdigest() != config["sha256"][name]:
        raise ValueError("mismatched dependency")
    return content


def configure(box):
    checked("session-jail")
    # Extract in the existing network-disabled, resource-limited sandbox.
    with slots:
        for name in config["assets"].get(box.name, []):
            box.call(
                "cd / && tar --no-same-owner --skip-old-files -xf -",
                stdin=checked(name + ".tar"),
                check=True,
                timeout=50,
            )
            if name == "pandas":
                box.env["PIP_FIND_LINKS"] = "file:///opt/offline/wheels"
            elif name == "asr":
                box.env["WHISPER_MODEL"] = "/opt/offline/ggml-tiny.en.bin"
    if box.name in config["hold"]:
        raise RuntimeError("Task requires unavailable sandbox functionality")
    box.call("mkdir -p /proc", check=True)
    box._session = PrivateSession(binary, box.root, box.cwd, box.env, public=box.name in config["allow_public"])
    box.call("source /tmp/.env; export -p >/tmp/.env", check=True)


def before_grade(box):
    if box.name in config["reset_for_grader"]:
        # These graders stop the solver's service and start an independent
        # test server. End the process namespace without changing the files.
        box._session.close()
        box._session = None
        box.call("rm -f /dev/urandom", check=True)
        box._session = PrivateSession(binary, box.root, box.cwd, box.env, public=False)
    elif box._session.proxy is not None:
        box._session.proxy.close()
        box._session.proxy = None
