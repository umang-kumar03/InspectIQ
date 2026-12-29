import argparse
import json
import re
from pathlib import Path

import torch

from src.inspectiq.data import acquire, collect, digest, save, split_rows, target_count
from src.inspectiq.train import experiment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("private"))
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--revision")
    parser.add_argument("--target", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(Path("configs/default.json").read_text())
    if args.target is not None:
        cfg["target"] = target_count(args.target)
    if args.batch is not None:
        cfg["batch"] = args.batch
    root = args.root.resolve()
    out = args.out.resolve()
    for folder in (root, out):
        folder.mkdir(exist_ok=True, parents=True)
    if not args.local:
        acquire(root, cfg, args.revision)
    pin = root / "revision.txt"
    sha = pin.read_text().strip() if pin.exists() else args.revision
    if (
        not sha
        or not re.fullmatch("[0-9a-f]{40}", sha)
        or (args.revision and args.revision != sha)
    ):
        parser.error("Supply the dataset commit with --revision or revision.txt")
    cfg["revision"] = sha
    from src.inspectiq.data import audit

    records = collect(root, out)
    while not args.local and len(records) < cfg["target"]:
        previous = json.loads((root / "downloads.json").read_text())["annotation_count"]
        acquire(root, cfg, sha, minimum=previous + 1)
        if (
            json.loads((root / "downloads.json").read_text())["annotation_count"]
            <= previous
        ):
            break
        records = collect(root, out)
    rows = split_rows(records, cfg["target"], cfg["seed"])
    target_count(len(rows))
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(
        json.dumps(rows)
    ):
        raise ValueError("Manifest changed. Choose a new --out")
    save(manifest, rows)
    report = dict(
        **audit(rows),
        decoded_unique=len(records),
        dimensions=sorted(set(str(r["size"]) for r in rows)),
        sha256=digest(manifest),
        revision=sha,
    )
    save(out / "audit.json", report)
    print(report)
    if not args.audit_only:
        torch.set_num_threads(4)
        experiment(root, out, rows, cfg)
        save(out / "audit.json", report)


if __name__ == "__main__":
    main()
