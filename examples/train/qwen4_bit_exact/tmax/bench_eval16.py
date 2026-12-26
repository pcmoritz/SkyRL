"""Fixed, one-sample, isolated held-out checks. These attempts never enter the optimizer."""

import asyncio, json, os, time
from collections import Counter
from types import SimpleNamespace
from pathlib import Path
import yaml
from tmax_box import env_src, tool
from bench_box import DATA, cfgs


def atomic(path, value):
    t = path.with_suffix(".tmp")
    t.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
    t.replace(path)


def make_rows(g, split):
    p = yaml.safe_load((env_src / "vanillux_prompts.yaml").read_text())
    rows = []
    for index, k in enumerate(sorted(cfgs[split])):
        question = (DATA / split / k / "instruction.md").read_text().strip()
        msg = [
            dict(role="system", content=p["system_template"]),
            dict(role="user", content=p["instance_template"].replace("{{task}}", question)),
        ]
        ids = g.tok.apply_chat_template(msg, tools=[tool], tokenize=True, return_dict=False, add_generation_prompt=True)
        assert ids and len(ids) < 67584
        rows.append(dict(split=split, index=index, task=k, prompt=ids))
    return rows


async def evaluate(g, step, split):
    out = g.work / "eval" / split / f"{step:05}"
    out.mkdir(exist_ok=True, parents=True)
    rows = make_rows(g, split)
    assert len(rows) == {"tblite": 95, "tb2": 78}[split]
    g.turns = g.total = g.finished = 0
    g.event("eval_start", split=split, step=step, attempts=len(rows), max_prompt=max(len(x["prompt"]) for x in rows))
    start = time.monotonic()
    slots = asyncio.Semaphore(96)

    async def run(row):
        k = row["task"]
        tid = SimpleNamespace(repetition_id=0, to_string=lambda: f"eval-{split}-{k}")
        async with slots:
            try:
                data = await g.attempt(row, tid, step)
                grade = data["grader"]
                result = dict(
                    task=k,
                    seed=data["seed"],
                    reward=data["reward"],
                    stop=data["stop"],
                    seconds=data["seconds"],
                    tokens=sum(data["mask"]),
                    grader=grade.get("mode"),
                    rc=grade.get("rc"),
                    image=data["digest"],
                )
            except Exception as exc:
                # No fallback sampling or replacement tasks on a verifier error.
                result = dict(task=k, reward=0, stop="infrastructure_error", error=type(exc).__name__)
                g.event("eval_error", step=step, split=split, task=k, kind_of_error=type(exc).__name__)
            g.finished += 1
            atomic(out / (k + ".json"), result)
            if g.finished == 1 or g.finished % 10 == 0 or g.finished == len(rows):
                g.event("eval_trials", step=step, split=split, finished=g.finished, count=len(rows))
            return result

    results = await asyncio.gather(*(run(r) for r in rows))
    stops = Counter(x["stop"] for x in results)
    errors = stops["infrastructure_error"] + stops["verifier_error"]
    passed = sum(x["reward"] for x in results)
    stats = dict(
        step=step,
        split=split,
        passes=passed,
        total=len(rows),
        rate=passed / len(rows),
        errors=errors,
        stops=dict(stops),
        seconds=round(time.monotonic() - start, 1),
        offline_subset=True,
        attempts_per_task=1,
    )
    g.event("eval_result", **stats)
    atomic(out / "summary.json", dict(stats, results=results))
    if split == "tblite":
        from durable16 import select

        await asyncio.to_thread(select, stats, g.event)
    return {f"eval/{split}_subset/{key}": stats[key] for key in ("passes", "total", "rate", "errors")}
