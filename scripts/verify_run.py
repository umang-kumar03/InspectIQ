"""Check an extracted private InspectIQ run without training or changing the split."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from mlflow.tracking import MlflowClient

from src.inspectiq.data import audit, digest
from src.inspectiq.inference import CNN, load
from src.inspectiq.train import breakdown, metrics


def verify(folder, reference):
    def read(name):
        return json.loads((folder / name).read_text())

    def require(ok, message):
        if not ok:
            raise ValueError(message)

    rows = read("manifest.json")
    manifest_hash = digest(folder / "manifest.json")
    cfg = read("config.json")
    report = read("audit.json")
    locked = read("locked.json")
    require(
        manifest_hash
        == digest(reference)
        == cfg["data_hash"]
        == report["sha256"]
        == locked["data_hash"],
        "Manifest mismatch",
    )
    require(report["revision"] == cfg["revision"], "Dataset revision mismatch")
    counts = json.loads(json.dumps(audit(rows)))
    require(all(report[k] == v for k, v in counts.items()), "Inconsistent split counts")
    code = hashlib.sha256(
        b"".join(p.read_bytes() for p in sorted(Path("src/inspectiq").glob("*.py")))
    ).hexdigest()
    require(code == cfg["code"], "Training code mismatch")
    client = MlflowClient(tracking_uri=(folder / "mlruns").resolve().as_uri())
    comparison = read("comparison.json")
    require(sorted(r["depth"] for r in comparison) == [3, 4, 5], "Missing model")
    for row in comparison:
        depth = row["depth"]
        run = client.get_run(row["run"])
        require(
            run.info.status == "FINISHED"
            and run.data.params["data_hash"] == manifest_hash
            and int(run.data.params["depth"]) == depth,
            "MLflow metadata mismatch",
        )
        require(row == read(f"d{depth}/validation.json"), "Validation record mismatch")
        for k in (
            "f1",
            "precision",
            "recall",
            "ap",
            "auc",
            "threshold",
            "accuracy",
            "macro_f1",
        ):
            require(
                np.isclose(run.data.metrics[k], row[k], rtol=1e-10),
                f"MLflow mismatch {k}",
            )
        best = folder / f"d{depth}/best.pt"
        logged = (
            folder
            / "mlruns"
            / run.info.experiment_id
            / row["run"]
            / "artifacts/best.pt"
        )
        require(
            digest(best) == digest(logged) == row["weights_sha"],
            "Checkpoint checksum mismatch",
        )
        net = CNN(depth)
        net.load_state_dict(torch.load(best, map_location="cpu", weights_only=True))
        require(
            sum(p.numel() for p in net.parameters()) == row["parameters"],
            "Parameter count mismatch",
        )
        print(depth, run.info.status, row["run"], row["f1"])
    winner = max(comparison, key=lambda r: (r["f1"], r["recall"], -r["parameters"]))
    model, meta = load(folder / "bundle.pt")
    require(all(meta[k] == v for k, v in locked.items()), "Bundle metadata mismatch")
    require(
        meta["depth"] == winner["depth"]
        and meta["threshold"] == winner["threshold"]
        and meta["version"] == winner["weights_sha"][:16],
        "Winner mismatch",
    )
    weights = torch.load(
        folder / f"d{winner['depth']}/best.pt", map_location="cpu", weights_only=True
    )
    torch.testing.assert_close(model.state_dict(), weights, rtol=0, atol=0)
    test = [r for r in rows if r["split"] == "test"]
    with np.load(folder / "test.npz", allow_pickle=False) as f:
        y, p = f["y"], f["p"]
    require(
        np.array_equal(y, [r["label"] for r in test])
        and p.shape == y.shape
        and np.all((p >= 0) & (p <= 1)),
        "Invalid predictions",
    )
    t = meta["threshold"]
    saved = read("test.json")
    require(meta["metrics"] == saved, "Test report mismatch")
    computed = metrics(y, p, t) | {"by_category": breakdown(test, y, p, t)}
    torch.testing.assert_close(
        computed, {k: saved[k] for k in computed}, rtol=1e-10, atol=1e-12
    )
    require(
        read("errors.json")
        == [r for r, pred in zip(test, p >= t) if r["label"] != pred],
        "Error list mismatch",
    )
    print(len(test), computed["matrix"], digest(folder / "bundle.pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("private/manifest.json"))
    args = parser.parse_args()
    verify(args.folder, args.reference)
