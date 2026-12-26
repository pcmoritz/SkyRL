"""Read-only compatibility audit of the Tmax task manifests, instructions and graders."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import tomllib

TASK = re.compile(r"task_\d{6}_[a-f0-9]{8}")


def inspect_task(k, instruction, setup, grader, internet):
    def found(pattern, text):
        return bool(re.search(pattern, text, re.I))

    proc = found(
        r"(?<!\w)(?:pgrep|pidof)\b|/proc/(?:[0-9]|net|self|\{|%|['\"])|(?:listdir|iterdir|glob|Path|scandir)\(.{0,18}/proc['\"]|psutil\.process_iter",
        grader,
    )
    local = found(
        r"\b(?:socket\.|requests\.(?:get|post|request|head|put)\(|localhost|127\.0\.0\.1|0\.0\.0\.0|AF_UNIX|TCPServer|HTTPServer|ThreadingHTTPServer|grpc\.(?:server|insecure_channel)|urlopen\(|websockets?\.connect)",
        grader,
    )
    public = found(r"https?://|\b(?:curl|wget|git clone|install|download|fetch)\b", instruction)
    speech = (
        found(
            r"\b(?:whisper|speech[- ]to[- ]text|speech recognition|transcrib\w*|transcri(?:pt|ption)s?)\b", instruction
        )
        and found(r"\b(?:audio|wav|mp3|voice|speech|voicemail|whisper)\b", instruction)
        and not found(r"(?:mock|dummy) whisper|whisper\.cpp|pocketsphinx", setup)
    )
    # Only discard the guest processes at handoff for graders that explicitly
    # replace the candidate's service with their own clean test server.
    resets = found(
        r"def (?:kill_existing_port_8000_listener|_stop_existing_servers|stop_port)\(|stop_listener\(\)\s*\{", grader
    )
    if found(r"/proc/.{0,24}/(?:maps|exe)|os\.readlink.{0,40}/proc/self/fd", grader):
        resets = False
    reasons = []
    if proc and not resets:
        reasons.append("requires_guest_procfs")
    if found(r"\b(?:modprobe |mount -t |docker run |systemctl (?:start|restart) )", grader):
        reasons.append("requires_host_services")
    # The rootless guest maps a single UID/GID. These graders switch identities
    # after the submitted program has finished, even when its output is correct.
    if found(
        r"""\brunuser\b[^\n]{0,42}?(?:--user|-u)\b|shutil\.which\(['"]runuser['"]\)"""
        r"""|\bos\.(?:set(?:uid|gid|groups)|initgroups)\("""
        r"""|(?<![\w-])su(?:["']\s*,\s*["']|\s+)(?:-s\b|-l\b|-(?=["'\s]))""",
        grader,
    ):
        reasons.append("requires_guest_user_switch")
    assets = []
    if speech:
        assets.append("asr")
    if found(r"\bdownload\b.{0,110}\bjq\b", instruction.replace("\n", " ")):
        assets.append("jq")
    if found(r"(?:install|venv).{0,80}\bpandas\b", instruction.replace("\n", " ")) and not found(
        r"pip3? install[^\n]*pandas", setup
    ):
        assets.append("pandas")
    return dict(
        task=k,
        allow_internet=internet,
        local_service=local,
        public_inputs=public,
        reset_for_grader=bool(proc and resets),
        assets=assets,
        hold=reasons,
    )


def load_task(root, k):
    if not TASK.fullmatch(k):
        raise ValueError(k)
    t = root / k

    def content(p):
        if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(t.resolve()):
            raise ValueError(p)
        return p.read_text(errors="replace")

    meta = tomllib.loads(content(t / "task.toml"))
    if meta["metadata"]["task_id"] != k:
        raise ValueError(k)
    tests = [t / "tests/test.sh"] + [
        x for x in sorted((t / "tests").iterdir()) if x.name != "test.sh" and x.suffix in (".py", ".sh")
    ]
    return inspect_task(
        k,
        content(t / "instruction.md"),
        content(t / "setup.sh"),
        "\n".join(content(p) for p in tests),
        meta["environment"].get("allow_internet") is True,
    )


def output(rows):
    return {
        "eligible": sum(not row["hold"] for row in rows.values()),
        "count": len(rows),
        "reasons": dict(Counter(r for row in rows.values() for r in row["hold"])),
        "tasks": rows,
    }


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("run", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    names = set(json.loads((args.run / "original.json").read_bytes()))
    names.update(p.stem for p in (args.run / "verified").glob("task_*.json"))
    with ThreadPoolExecutor(max_workers=8) as executor:
        rows = {x["task"]: x for x in executor.map(lambda k: load_task(args.data, k), sorted(names))}
    result = output(rows)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, sort_keys=True)
    print({k: v for k, v in result.items() if k != "tasks"})
