"""Select the best held-out score, retain native training state and restore checked copies."""

import json, shutil, sys, time
from storage16 import (
    BASE,
    C,
    E,
    R,
    S,
    aws,
    best,
    index,
    local_ok,
    marker,
    materialize,
    publish,
    read,
    sizes,
    stepkey,
    wait,
    write,
)
from storage16 import before_save as before_save, queue_save as queue_save
import storage_guard16 as sg


def prepare_export(step):
    global E
    wait()
    E = sg.plan("exports_wide01", step)
    if (E / stepkey(step)).exists():
        raise FileExistsError(E / stepkey(step))
    return E


def assemble(folder):
    from complete_export import complete

    if not (folder / "hf" / "model.safetensors.index.json").is_file():
        tmp = folder / ("assembling_" + str(time.time_ns()))
        complete(BASE, folder / "policy", tmp)
        tmp.rename(folder / "hf")


def select(stats, event):
    n = stats["step"]
    from bench_scores import graded

    graded(stats, R / "eval" / "tblite" / f"{n:05}", write, event)
    current = read(best)
    assert stats["total"] == 95 and stats["split"] == "tblite"
    if stats["errors"] >= stats["total"]:
        raise RuntimeError("All TB-Lite trials failed in the harness")
    # The unchanged base is a candidate. The earlier checkpoint wins ties.
    improved = current is None or stats["mean_score"] > current["mean_score"]
    item = dict(stats)
    if n > 0:
        folder = E / stepkey(n)
        assert folder.parent == E and not folder.is_symlink() and (folder / "policy").is_dir()
        sg.destination(folder, "exports_wide01", n)
        if improved or n == 500:
            assemble(folder)
            name = "weights/" + stepkey(n) + "/policy"
            if n == 25 and (R / "history" / "restore10_20261224_105821" / "best.json").exists():
                name = "weights/" + (R / "current_job").read_text().strip() + "/" + stepkey(n) + "/policy"
            item.update(path=name, sizes=publish(folder / "policy", name))
            if n == 500:
                marker("FINAL.json", item)
        else:
            shutil.rmtree(folder)
    if improved:
        marker("BEST.json", item)
        write(best, item)
        event(
            "best",
            step=n,
            mean_score=item["mean_score"],
            passes=item["passes"],
            total=item["total"],
            errors=item["errors"],
        )
    if n > 0 and (improved or n == 500):
        sg.release(folder, n, "exports_wide01", item, "BEST.json" if improved else "FINAL.json")
        event("export_cache_released", step=n)
    write(R / "eval" / "tblite" / f"{n:05}" / "selection.json", read(best))


def restore_best():
    item = read(best)
    if not item:
        item = json.loads(aws("s3", "cp", S + "/BEST.json", "-", "--only-show-errors"))
        write(best, item)
    n = item["step"]
    if n > 0:
        folder = sg.plan("exports_wide01", n) / stepkey(n)
        materialize(folder / "policy", item["path"], item["sizes"])
        if not (folder / "hf" / "model.safetensors.index.json").is_file():
            import contextlib

            with contextlib.redirect_stdout(sys.stderr):
                assemble(folder)
        (R / "final_export.path").write_text(str(folder / "hf"))
    return n


def restore():
    saved = json.loads(aws("s3", "cp", S + "/RECOVERY.json", "-", "--only-show-errors"))
    item = saved[0]
    n = item["step"]
    assert item["path"] == "checkpoints/" + stepkey(n)
    sg.mounts()
    sg.remote(item)
    # Never re-download an already verified copy.
    found = [
        base / stepkey(n) for base in (C,) if (base / stepkey(n)).is_dir() and sizes(base / stepkey(n)) == item["sizes"]
    ]
    dst = found[0] if found else sg.plan("checkpoints10", n, sum(item["sizes"].values())) / stepkey(n)
    if dst.exists():
        sg.destination(dst, "checkpoints10", n)
        if sizes(dst) != item["sizes"]:
            raise FileExistsError(dst)
    materialize(dst, item["path"], item["sizes"])
    sg.destination(dst, "checkpoints10", n)
    if local_ok(dst) != item["sizes"]:
        raise RuntimeError("bad restore inventory")
    write(index, saved)
    return dst


if __name__ == "__main__":
    if sys.argv[1] == "restore":
        print(restore())
    if sys.argv[1] == "best":
        print(restore_best())
