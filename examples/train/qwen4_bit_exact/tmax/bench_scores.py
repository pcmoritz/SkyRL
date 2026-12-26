"""Keep fractional TB-Lite grader credit distinct from full passes and grader failures."""

import gzip, json, re, math
from collections import Counter
import os
from pathlib import Path


def task_score(root, raw):
    result = dict(raw)
    result["score"] = float(raw.get("reward", 0.0))
    if raw["stop"] == "verifier_error" and raw.get("grader") == "test.sh" and raw.get("rc") == 0:
        with gzip.open(root / (raw["task"] + ".json.gz"), "rt") as f:
            g = json.load(f)["grader"]
        # Only accept a completed native grader's exact reward confirmation.
        found = re.findall(
            r"(?m)^✓ Grader validation completed\. Score: ([0-9eE+.-]+) written to reward\.txt\s*$", g["log"]
        )
        if len(found) == 1 and 0.0 < float(found[0]) < 1.0:
            result.update(score=float(found[0]), stop="submit", score_source="grader_confirmation")
    score = result["score"]
    assert math.isfinite(score) and 0 <= score <= 1
    result["reward"] = int(score == 1)
    return result


def score_group(root, results):
    rows = [task_score(root, r) for r in results]
    assert rows and len(set(r["task"] for r in rows)) == len(rows)
    count = len(rows)
    passes = sum(r["score"] == 1 for r in rows)
    partial = sum(0 < r["score"] < 1 for r in rows)
    mean = math.fsum(r["score"] for r in rows) / count
    statuses = Counter(r["stop"] for r in rows)
    return (
        dict(
            total=count,
            passes=passes,
            partial=partial,
            mean_score=mean,
            rate=passes / count,
            stops=dict(statuses),
            errors=sum(statuses[s] for s in ("infrastructure_error", "verifier_error")),
        ),
        rows,
    )


def graded(stats, root, write, event):
    raw = json.loads((root / "summary.json").read_text())
    normalized, rows = score_group(root, raw["results"])
    assert normalized["total"] == 95
    stats.update(normalized)
    write(root / "summary.json", dict(stats, results=rows))
    event("eval_scored", **stats)


if __name__ == "__main__":
    root = Path(os.environ["RUN_DIR"]) / "eval" / "tblite" / "00000"
    print(
        score_group(
            root, [json.loads(f.read_text()) for f in root.glob("*.json") if f.stem not in ("selection", "summary")]
        )[0]
    )
