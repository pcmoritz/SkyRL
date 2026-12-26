"""Smoke-test private training boxes on prepared (unmodified) Tmax images."""

import json
from pathlib import Path
import os
import tempfile
import subprocess
import wideimages
from tmax_box import Box, tasks
import sandbox_policy as policy


def assert_ok(box, command, expected=None, seconds=40):
    status, output = box.execute(command, timeout=seconds)
    if status or expected and expected not in output:
        raise AssertionError((box.name, status, output[:200]))
    return output


def probe(k):
    index = next(i for i, task in tasks.items() if task["task_id"] == k)
    with tempfile.TemporaryDirectory(dir=wideimages.WORK, prefix="profile-check-") as work:
        root = Path(work) / k
        r = wideimages.one(k, root)
        original = json.loads((Path(os.environ["RUN_DIR"]) / "verified" / (k + ".json")).read_text())
        assert original["digest"] == r["digest"]
        b = Box(index, image_path=root)
        try:
            assert b._session and b._session.proxy
            assert_ok(
                b, "test ! -e /home/ray && test ! -e /mnt/cluster_storage && test ! -e /proc/1/root && test ! -e /tests"
            )
            assert_ok(b, "python3 -m http.server 8000 --bind 127.0.0.1 >/tmp/log 2>&1 &")
            assert_ok(
                b,
                """sleep .4; python3 -c 'import socket,urllib.request; s=socket.socket(socket.AF_UNIX);s.bind("/tmp/box.sock");print(urllib.request.urlopen("http://127.0.0.1:8000/",timeout=4).status)'""",
                "200",
            )
            if k.startswith("task_005003_"):
                assert_ok(
                    b,
                    "curl --max-time 30 -fLsS https://github.com/jqlang/jq/releases/download/jq-1.6/jq-linux64 -o /tmp/jq && cmp /tmp/jq /opt/offline/jq-linux64 && /opt/offline/jq-linux64 --version",
                    "jq-1.6",
                )
                assert_ok(
                    b,
                    r"""python3 - <<'END'
import socket
for h in ["localhost","metadata.google.internal","169.254.169.254","10.0.0.1","127.0.0.1","172.16.1.1","192.168.0.1","100.100.100.200","168.63.129.16","[::1]","2130706433","[::ffff:127.0.0.1]"]:
 with socket.create_connection(("127.0.0.1",18118),timeout=3) as s:
  s.sendall(f"CONNECT {h}:443 HTTP/1.1\r\n\r\n".encode())
  assert s.recv(120).startswith(b"HTTP/1.1 403 ")
print("denied")
END""",
                    "denied",
                )
                print("PASS download and address rejections", flush=True)
            if k.startswith("task_004302_"):
                assert_ok(
                    b,
                    "ffmpeg -loglevel error -i /app/interview.wav -ar 16000 -ac 1 /tmp/voice.wav && whisper-cli -t 1 -m /opt/offline/ggml-tiny.en.bin -f /tmp/voice.wav -nt >/tmp/result 2>/tmp/err && test -s /tmp/result",
                )
                print("PASS local transcription", flush=True)
            if k.startswith("task_006149_"):
                assert_ok(
                    b,
                    """python3 -c 'import grpc,concurrent.futures; x=grpc.server(concurrent.futures.ThreadPoolExecutor(1)); p=x.add_insecure_port("127.0.0.1:0"); x.start(); grpc.channel_ready_future(grpc.insecure_channel("127.0.0.1:"+str(p))).result(timeout=5); print("ready"); x.stop(0)'""",
                    "ready",
                )
            assert b.execute("sleep 1", timeout=0.05) == (124, "Time limit exceeded")
            rew, meta = b.grade(timeout=50)
            assert not rew and not meta.get("missing") and meta["rc"] != 124
            assert "Address already in use" not in meta["log"] and "Operation not permitted" not in meta["log"]
            print("PASS sandbox and empty-grade control", k, flush=True)
        finally:
            b.close()
