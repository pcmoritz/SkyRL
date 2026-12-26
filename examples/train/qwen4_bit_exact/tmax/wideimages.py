"""Populate a bounded local batch of unpacked, pinned Tmax images."""

import hashlib, json, os, subprocess, tarfile, io, tempfile, shutil, time, re, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import tmax_box as box
import wide_toolchain as tc

N = Path(os.environ["RUN_DIR"])
W = Path(os.environ["W"])
WORK = W / "wide01"
WORK.mkdir(exist_ok=True, mode=0o700)
I = N / "images"


def stamp():
    return time.strftime("%H:%M:%S", time.gmtime())


def blob(d):
    dig = d["digest"].removeprefix("sha256:")
    assert re.fullmatch("[0-9a-f]{64}", dig)
    p = I / "sha256" / dig
    assert p.stat().st_size == d["size"]
    return p


def one(key, path):
    assert shutil.disk_usage(W).free > 680 * 2**30 and path.resolve().is_relative_to(WORK)
    r = json.loads((I / (key + ".json")).read_text())
    assert r["task"] == key and box.tasks[r["index"]]["task_id"] == key
    info = r["manifest"]
    path.mkdir(mode=0o700)
    config = blob(info["config"]).read_bytes()
    assert "sha256:" + hashlib.sha256(config).hexdigest() == info["config"]["digest"]
    (path / "config").write_bytes(config)
    (path / "manifest").write_text(json.dumps(info))
    root = path / "rootfs"
    root.mkdir()
    with tempfile.TemporaryFile(dir=WORK) as f:
        with tarfile.open(fileobj=f, mode="w") as tar:
            cfg = info["config"]["digest"]
            h = tarfile.TarInfo(cfg)
            h.size = len(config)
            tar.addfile(h, io.BytesIO(config))
            layers = []
            seen = set()
            for entry in info["layers"]:
                p = blob(entry)
                name = p.name + ".tar.gz"
                layers.append(name)
                if name in seen:
                    continue
                seen.add(name)
                with p.open("rb") as src:
                    assert hashlib.file_digest(src, "sha256").hexdigest() == p.name
                    src.seek(0)
                    h = tarfile.TarInfo(name)
                    h.size = p.stat().st_size
                    tar.addfile(h, src)
            desc = json.dumps(
                [dict(Config=cfg, RepoTags=["registry-1.docker.io/" + r["image"]], Layers=layers)]
            ).encode()
            h = tarfile.TarInfo("manifest.json")
            h.size = len(desc)
            tar.addfile(h, io.BytesIO(desc))
        f.seek(0)
        with subprocess.Popen(
            [W / "restore/crane", "export", "-", "-"], stdin=f, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        ) as proc:
            try:
                subprocess.run(
                    ["bsdtar", "--no-same-owner", "-xf", "-", "-C", root],
                    stdin=proc.stdout,
                    stderr=subprocess.DEVNULL,
                    check=True,
                    timeout=200,
                )
                assert proc.wait(timeout=10) == 0
            finally:
                if proc.poll() is None:
                    proc.kill()
    (path / "ready").touch()
    return r


def stage(keys):
    child = tempfile.TemporaryDirectory(prefix="train-", dir=WORK)
    path = Path(child.name)
    ks = [k for k in keys if (N / "verified" / (k + ".json")).exists()]

    def populate(k):
        s = json.loads((N / "verified" / (k + ".json")).read_text())
        r = one(k, path / k)
        assert s["digest"] == r["digest"] and s["index"] == r["index"]

    with ThreadPoolExecutor(4) as jobs:
        list(jobs.map(populate, ks))
    os.environ["WIDE_ACTIVE"] = str(path)
    return child


def preflight(k):
    output = N / "verified" / (k + ".json")
    reject = N / "rejected" / (k + ".json")
    if output.exists() or reject.exists():
        return
    try:
        with tempfile.TemporaryDirectory(dir=WORK, prefix="check-") as temp:
            path = Path(temp) / k
            r = one(k, path)
            b = box.Box(r["index"], image_path=path)
            try:
                result = tc.probe(b)
                assert result["state"] in ("ok", "repair"), "toolchain"
                assert (
                    b.call("test ! -e /mnt/cluster_storage && test ! -e /home/ray && test ! -e /tests", timeout=10)[0]
                    == 0
                ), "sandbox"
                rew, meta = b.grade(timeout=40)
                if rew:
                    raise ValueError("already passes")
                if meta.get("missing") or meta.get("rc") == 124:
                    raise ValueError("no valid grade")
                result.update(task=k, index=r["index"], digest=r["digest"], empty_reward=rew)
            finally:
                b.close()
        tmp = output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result))
        tmp.replace(output)
    except Exception as e:
        reason = str(e) if str(e) in ("toolchain", "sandbox", "already passes", "no valid grade") else type(e).__name__
        reject.write_text(json.dumps(dict(task=k, reason=reason)))
        print(stamp(), "skip", k, reason, flush=True)


if __name__ == "__main__":
    assert len(box.tasks) > 4000
    end = time.monotonic() + 3 * 3600
    with ThreadPoolExecutor(4) as th:
        checked = set()
        while time.monotonic() < end and not (N / "stop_prepare").exists():
            files = sorted(p.stem for p in I.glob("task_*.json") if p.stem not in checked)
            if not files:
                log = (N / "fetch.log").read_text().splitlines()
                if log and " done " in log[-1]:
                    break
                time.sleep(10)
                continue
            for offset in range(0, len(files), 12):
                ks = files[offset : offset + 12]
                list(th.map(preflight, ks))
                checked.update(ks)
                n = len(list((N / "verified").glob("*.json")))
                print(stamp(), "validated", n, "of", len(checked), flush=True)
                if n == 0 and len(checked) >= 12:
                    raise RuntimeError("no usable images")
                if (N / "stop_prepare").exists():
                    break
    print("Complete", stamp())
