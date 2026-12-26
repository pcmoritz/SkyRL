"""Offline benchmark environments. Only the read-only image cache is shared across trials."""

import tarfile, shutil, threading, time, re, sys, os, json, subprocess, tempfile, io
from pathlib import Path
from tmax_box import Box
from inventory import DATA

B = Path(os.environ["B"])
R = Path(os.environ["RUN_DIR"])
pool = Path("/dev/shm/tmax-bench10")
pool.mkdir(mode=0o700, exist_ok=True)
slots = threading.Semaphore(5)
cfgs = {s: json.loads((R / (s + ".json")).read_text()) for s in ("tblite", "tb2")}


def unpack(split, k, target):
    row = json.loads((B / "meta" / f"{split}.{k}.json").read_text())
    assert row["name"] == k and row["repo"] == cfgs[split][k]["repo"]
    desc = row["manifest"]
    cfg = desc["config"]["digest"]
    layers = []
    with tempfile.TemporaryFile(dir=pool) as f:
        with tarfile.open(fileobj=f, mode="w") as tar:
            config = B / "sha" / cfg[7:]
            tar.add(config, arcname=cfg)
            found = set()
            for layer in desc["layers"]:
                name = layer["digest"][7:]
                assert re.fullmatch("[0-9a-f]{64}", name)
                path = B / "sha" / name
                assert path.stat().st_size == layer["size"]
                layers.append(name + ".tar.gz")
                if name in found:
                    continue
                found.add(name)
                tar.add(path, arcname=layers[-1])
            m = json.dumps([dict(Config=cfg, RepoTags=[row["repo"] + ":frozen"], Layers=layers)]).encode()
            info = tarfile.TarInfo("manifest.json")
            info.size = len(m)
            tar.addfile(info, io.BytesIO(m))
        f.seek(0)
        with subprocess.Popen(
            [B.parent / "restore/crane", "export", "-", "-"], stdin=f, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        ) as proc:
            subprocess.run(
                ["bsdtar", "--no-same-owner", "-xf", "-", "-C", target],
                stdin=proc.stdout,
                stderr=subprocess.DEVNULL,
                timeout=360,
                check=True,
            )
            assert proc.wait() == 0
    return json.loads(config.read_bytes())["config"]


class BenchBox(Box):
    def __init__(self, split, name):
        self.name = name
        self.split = split
        self.taskpath = DATA / split / name
        self.temp = tempfile.TemporaryDirectory(dir=pool)
        self.root = Path(self.temp.name)
        with slots:
            info = unpack(split, name, self.root)
        self.env = {
            k: v
            for k, v in (s.split("=", 1) for s in info.get("Env", []) if "=" in s)
            if k
            in (
                "PATH",
                "PYTHONPATH",
                "LANG",
                "JAVA_HOME",
                "GOPATH",
                "GOROOT",
                "VIRTUAL_ENV",
                "LD_LIBRARY_PATH",
                "NODE_PATH",
                "CARGO_HOME",
                "RUSTUP_HOME",
                "CONDA_PREFIX",
                "LC_ALL",
            )
        }
        self.env.update(
            HOME="/root",
            PYTHONHASHSEED="42",
            LANG="C.UTF-8",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            GOMAXPROCS="2",
            UV_OFFLINE="1",
            PIP_NO_INDEX="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        self.cwd = "/"
        actual = info.get("WorkingDir") or "/"
        self.call(
            'mkdir -p /tmp /logs/verifier /root /dev "$1"; touch /dev/null; cd "$1" && pwd >/tmp/.cwd; export -p >/tmp/.env; test -x /bin/bash',
            actual,
            check=True,
        )
        self.call("cat > /dev/urandom; cp /dev/urandom /dev/random", stdin=os.urandom(65536), check=True)
        self.cwd = actual
        self.image_digest = json.loads((B / "meta" / f"{split}.{name}.json").read_text())["digest"]

    def grade(self):
        data = subprocess.check_output(["tar", "-C", self.taskpath, "-cf", "-", "tests"])
        self.call(
            "cd / && rm -rf /tests /logs/verifier /checker && mkdir -p /logs/verifier && tar --no-same-owner -xf -",
            stdin=data,
            check=True,
        )
        script = (self.taskpath / "tests/test.sh").read_text()
        # The verifier cannot fetch code at runtime. Supply its pytest dependencies
        # inside the jail only after submission. Use the original tests unmodified.
        offline = any(x in script for x in ("uvx", "uv run", "pip install", "apt-get", "uv add", "curl ", "wget "))
        test = re.search(r"(?:/tests/?|/app/)(test[_a-zA-Z0-9]*\.py)", script.replace('"', ""))
        if offline and test and (self.taskpath / "tests" / test.group(1)).is_file():
            verifier = B / ("verifier-tblite.tar" if self.split == "tblite" else "verifier-terminal.tar")
            with slots:
                self.call("cd / && tar --no-same-owner -xf -", stdin=verifier.read_bytes(), check=True)
            tool_path = ""
            native = "/checker/bin/python3"
            if self.split == "tb2":
                if self.name in {
                    "pytorch-model-cli",
                    "pytorch-model-recovery",
                    "torch-pipeline-parallelism",
                    "torch-tensor-parallelism",
                    "hf-model-inference",
                }:
                    # Only the trusted, prebuilt verifier archive goes into a newly created
                    # directory in the private guest root. No model commands run here.
                    with slots:
                        staging = Path(tempfile.mkdtemp(dir=self.root))
                        subprocess.run(
                            ["bsdtar", "--no-same-owner", "-xf", B / "verifier-torch.tar", "-C", staging],
                            timeout=90,
                            check=True,
                        )
                    tool_path = "/" + staging.name + "/checker/lib/python3.13/site-packages:"
                elif self.name == "mailman":
                    native = "/usr/bin/python3"
                    tool_path = "/checker/lib/python3.13/site-packages:"
                elif self.name == "train-fasttext" and (B / "verifier-fasttext.tar").exists():
                    self.call(
                        "cd / && tar --no-same-owner -xf -",
                        stdin=(B / "verifier-fasttext.tar").read_bytes(),
                        check=True,
                    )
            cmd = (
                'unset PYTHONHOME; export PYTHONPATH="'
                + tool_path
                + '$PWD:${PYTHONPATH:-}"; '
                + native
                + " -m pytest -rA /tests/"
                + test.group(1)
            )
            rc, log = self.call(cmd, timeout=600)
            valid = bool(
                rc in (0, 1)
                and re.search(r"\d+ (?:failed|passed)", log)
                and not any(
                    x in log for x in ("ERROR collecting", "Fatal Python error", "INTERNALERROR", "no tests ran")
                )
            )
            return int(rc == 0 and valid), dict(rc=rc, missing=not valid, log=log[-1200:], mode="offline_pytest")
        rc, log = self.call("bash /tests/test.sh", timeout=600)
        code, r = self.call("cat /logs/verifier/reward.txt")
        valid = not code and r.strip() in ("0", "1", "0.0", "1.0")
        return int(float(r)) if valid else 0, dict(rc=rc, missing=not valid, log=log[-1200:], mode="test.sh")


def probe(split, k):
    p = B / "probes" / f"{split}.{k}.json"
    if p.is_file():
        return
    try:
        box = BenchBox(split, k)
        try:
            assert box.execute(
                "test ! -e /mnt/cluster_storage && test ! -e /home/ray && test ! -e /tests && echo ok"
            ) == (0, "ok")
            s = (box.taskpath / "tests/test.sh").read_text()
            result = dict(ready=True, name=k, image=box.image_digest, cwd=box.cwd)
            if k in (
                "bash-log-processor-fix",
                "iris-dataset-classification",
                "container-registry-optimization",
                "application-debug",
                "csv-json-jsonl-merger",
                "chess-best-move",
                "regex-log",
                "numpy",
            ):
                reward, meta = box.grade()
                result.update(empty=reward, rc=meta["rc"], missing=meta["missing"], mode=meta["mode"])
                if meta["missing"]:
                    print("TESTSETUP", k, meta["log"][-250:], flush=True)
        finally:
            box.close()
        p.write_text(json.dumps(result))
        print("AVAILABLE", split, k, result.get("missing"), time.strftime("%T"), flush=True)
    except Exception as e:
        print("PROBE_FAILED", split, k, type(e).__name__, str(e)[:135], flush=True)


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor

    for s in sys.argv[1:]:
        with ThreadPoolExecutor(5) as pooler:
            list(pooler.map(lambda name: probe(s, name), cfgs[s]))
        print("TOTAL", s, len(list((B / "probes").glob(s + ".*.json"))), flush=True)
