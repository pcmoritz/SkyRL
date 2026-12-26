import ast
import json
import os
import subprocess
import tempfile
import threading
from pathlib import Path

ROOT = Path(os.environ["W"]) / "restore"
WIDE = Path(os.environ["RUN_DIR"])
tasks = {int(i): dict(task_id=k) for i, k in json.loads((WIDE / "ids.json").read_text()).items()}
from wide_toolchain import setup_runtime

env_src = ROOT / Path("upstream/training/open-instruct/open_instruct/environments")
source = (env_src / "swerl_vanillux_sandbox.py").read_text()
tool = ast.literal_eval("{" + source.split("_BASH_TOOL = {", 1)[1].split("\n}\n", 1)[0] + "}")
pool = Path("/dev/shm/q4-wide-" + str(os.getuid()))
pool.mkdir(exist_ok=True, mode=0o700)
copy_slots = threading.Semaphore(4)


class Box:
    def __init__(self, i, image_path=None):
        self.task = tasks[i]
        self.name = self.task["task_id"]
        path = image_path or (ROOT / "images" / self.name if i < 1000 else Path(os.environ["WIDE_ACTIVE"]) / self.name)
        assert (path / "ready").is_file()
        config = json.loads((path / "config").read_text())["config"]
        self.env = dict(
            s.split("=", 1)
            for s in config["Env"]
            if s.split("=")[0]
            in (
                "PATH",
                "LANG",
                "PYTHONPATH",
                "GOPATH",
                "JAVA_HOME",
                "LC_ALL",
                "GOROOT",
                "VIRTUAL_ENV",
            )
        )
        self.env.update(
            HOME="/root",
            LANG="C.UTF-8",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            GOMAXPROCS="2",
        )
        self.cwd = config.get("WorkingDir") or "/"
        self.temp = tempfile.TemporaryDirectory(dir=pool)
        self.root = Path(self.temp.name)
        with copy_slots:
            subprocess.run(
                ["cp", "-a", str(path / "rootfs") + "/.", self.root],
                check=True,
                timeout=150,
            )
        self.call(
            "mkdir -p /tmp /workspace /logs/verifier /output /root /dev; touch /dev/null; test -d /app || ln -s /workspace /app; pwd >/tmp/.cwd; export -p >/tmp/.env; test -x /bin/bash",
            check=True,
        )
        setup_runtime(self)
        if os.environ.get("TMAX_TRAIN_SANDBOX") == "public-v1" and type(self) is Box:
            from sandbox_policy import configure

            try:
                configure(self)
            except BaseException:
                self.close()
                raise

    def call(self, command, *args, stdin=b"", timeout=120, check=False, propagate_timeout=False):
        if getattr(self, "_session", None) is not None:
            return self._session.call(
                command, *args, stdin=stdin, timeout=timeout, check=check, propagate_timeout=propagate_timeout
            )
        cmd = [
            "/usr/bin/unshare",
            "-Urnifp",
            "--kill-child",
            str(ROOT / "jail"),
            self.root,
            self.cwd,
            "bash",
            "-c",
            command,
            "bash",
            *args,
        ]
        with tempfile.TemporaryFile() as out:
            try:
                p = subprocess.run(
                    cmd,
                    env=self.env,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    input=stdin,
                    timeout=timeout,
                    start_new_session=True,
                )
            except subprocess.TimeoutExpired:
                if propagate_timeout:
                    raise
                return 124, "Time limit exceeded"
            size = out.tell()
            out.seek(0)
            raw = out.read(10000)
            if size > 10000:
                out.seek(-5000, 2)
                raw = raw[:5000] + b"\n[Output truncated. Limit the output of your command.]\n" + out.read()
        result = raw.decode(errors="replace").rstrip()
        if check and p.returncode:
            raise RuntimeError((p.returncode, result[:500]))
        return p.returncode, result

    def execute(self, action, *, timeout=120, propagate_timeout=False):
        return self.call(
            'cd "$(cat /tmp/.cwd)" 2>/dev/null || true; source /tmp/.env || true; eval "$1"; rc=$?; pwd >/tmp/.cwd; export -p >/tmp/.env; exit "$rc"',
            action,
            timeout=timeout,
            propagate_timeout=propagate_timeout,
        )

    def grade(self, timeout=600):
        if getattr(self, "_session", None) is not None:
            from sandbox_policy import before_grade

            before_grade(self)
        data = subprocess.check_output(["tar", "-C", str((ROOT / "data/tasks") / self.name), "-cf", "-", "tests"])
        rc, out = self.call(
            "cd / && rm -rf /tests /logs/verifier && mkdir -p /logs/verifier && tar --no-same-owner -xf -",
            stdin=data,
            check=False,
        )
        if rc:
            # A broken guest cannot prepare the verifier. Treat it just like a
            # missing grade so the existing group-level loss mask applies.
            return 0, {"missing": True, "rc": rc, "stage": "grader_setup", "log": out[-800:]}
        rc, out = self.call("bash /tests/test.sh", timeout=timeout)
        code, s = self.call("cat /logs/verifier/reward.txt")
        if code or s not in ("0", "1", "0.0", "1.0"):
            return 0, {"missing": True, "log": out[-1200:], "rc": rc}
        return int(float(s)), {"rc": rc, "log": out[-800:]}

    def close(self):
        try:
            if getattr(self, "_session", None) is not None:
                self._session.close()
                self._session = None
        finally:
            self.temp.cleanup()
