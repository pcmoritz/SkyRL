from pathlib import Path
import tomllib, json, re

DATA = Path("/mnt/cluster_storage/tmax/data")
SKIP = {
    "tblite": set(
        "task-xxe-exploit cryptographic-protocol-verifier reverse-engineer-stack-vm chained-forensic-extraction_20260101_011957 protein-sequence".split()
    ),
    "tb2": set(
        "break-filter-js-from-html crack-7z-hash password-recovery dna-assembly dna-insert protein-assembly feal-differential-cryptanalysis feal-linear-cryptanalysis fix-code-vulnerability vulnerable-secret git-leak-recovery".split()
    ),
}


def inventory(split):
    rows = {}
    for path in sorted((DATA / split).iterdir()):
        if path.name in SKIP[split] or not path.is_dir():
            continue
        task = tomllib.loads((path / "task.toml").read_text())
        name = path.name
        assert re.fullmatch("[a-zA-Z0-9_\\.-]+", name)
        if split == "tblite":
            repo = "nousresearch/tblite-" + name.lower()
            tag = "latest"
        else:
            repo, tag = task["environment"]["docker_image"].split(":")
        assert re.fullmatch(r"(nousresearch/tblite-|alexgshaw/)[a-z0-9_.-]+", repo), repo
        rows[name] = dict(repo=repo, tag=tag)
    return rows


if __name__ == "__main__":
    for split in SKIP:
        rows = inventory(split)
        print(split, len(rows))
        Path(split + ".json").write_text(json.dumps(rows, indent=2))
