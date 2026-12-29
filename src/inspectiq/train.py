import hashlib
import json
import platform
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
from PIL import Image
from sklearn import metrics as sk
from torch.utils.data import DataLoader

from .data import Views, audit, digest, save
from .inference import CNN, PREP, WIDTHS, load


def threshold(y, p):
    precision, recall, t = sk.precision_recall_curve(y, p)
    f = 2 * precision * recall / (precision + recall + 1e-15)
    return float(t[max(range(len(t)), key=lambda i: (round(f[i], 12), recall[i]))])


def metrics(y, p, t):
    pred = np.asarray(p) >= t
    tn, fp, fn, tp = sk.confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    return dict(
        accuracy=sk.accuracy_score(y, pred),
        precision=sk.precision_score(y, pred, zero_division=0),
        recall=sk.recall_score(y, pred, zero_division=0),
        f1=sk.f1_score(y, pred, zero_division=0),
        macro_f1=sk.f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0),
        auc=sk.roc_auc_score(y, p) if len(set(y)) == 2 else None,
        ap=sk.average_precision_score(y, p) if sum(y) else None,
        matrix=[[tn, fp], [fn, tp]],
        fn=fn,
        fp=fp,
        missed_per100=100 * fn / (fn + tp) if fn + tp else None,
        alarms_per100=100 * fp / (fp + tn) if fp + tn else None,
    )


def breakdown(rows, y, p, t):
    cats = np.array([r["category"] for r in rows])
    return {c: metrics(y[cats == c], p[cats == c], t) for c in sorted(set(cats))}


def plot(rows, root, path):
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    for ax in axes.flat:
        ax.axis("off")
    for r, ax in zip(rows, axes.flat):
        with Image.open(root / r["path"]) as im:
            ax.imshow(im)
        ax.set_title(f"{r['category']} · y={r['label']}")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def atomic(obj, p):
    tmp = p.with_suffix(".part")
    torch.save(obj, tmp)
    tmp.replace(p)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    y, p = [], []
    for x, label in loader:
        y.extend(label.tolist())
        p.extend(model(x.to(device)).sigmoid().cpu().tolist())
    return np.array(y), np.array(p)


def curve(y, p, path):
    sk.PrecisionRecallDisplay.from_predictions(y, p)
    plt.savefig(path)
    plt.close()


def fit(depth, root, out, train, val, cfg, device):
    folder = out / f"d{depth}"
    folder.mkdir(exist_ok=True)
    result = folder / "validation.json"
    if result.exists():
        return json.loads(result.read_text())
    seed = cfg["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    model = CNN(depth).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "max", patience=2)
    amp = device == "cuda"
    scaler = torch.amp.GradScaler(device, enabled=amp)
    pos = sum(r["label"] for r in train)
    weight = (len(train) - pos) / pos
    lossfn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=device))
    loader = DataLoader(
        Views(root, train, True),
        batch_size=cfg["batch"],
        shuffle=True,
        num_workers=2 if amp else 0,
    )
    validation = DataLoader(Views(root, val), batch_size=cfg["batch"])
    last = folder / "last.pt"
    best = folder / "best.pt"
    state = dict(epoch=0, ap=-1, stale=0, elapsed=0.0, history=[])
    if last.exists():
        state = torch.load(last, weights_only=True, map_location="cpu")
        for module, key in [
            (model, "model"),
            (opt, "opt"),
            (sched, "sched"),
            (scaler, "scaler"),
        ]:
            module.load_state_dict(state[key])
    params = sum(p.numel() for p in model.parameters())
    with mlflow.start_run(run_id=state.get("run"), run_name=f"cnn-{depth}") as run:
        state["run"] = run.info.run_id
        mlflow.log_params(
            dict(
                **cfg,
                depth=depth,
                widths=WIDTHS[:depth],
                parameters=params,
                pos_weight=weight,
                optimizer="AdamW",
                dropout=0.3,
                amp=amp,
                preprocess=PREP,
            )
        )
        for epoch in range(state["epoch"], cfg["epochs"]):
            if state["stale"] >= cfg["patience"]:
                break
            torch.manual_seed(seed + epoch)
            start = time.perf_counter()
            model.train()
            total = 0
            for x, y in loader:
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device, enabled=amp):
                    loss = lossfn(model(x.to(device)), y.float().to(device))
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                total += loss.item() * len(y)
            y, p = predict(model, validation, device)
            ap = float(sk.average_precision_score(y, p))
            sched.step(ap)
            if ap > state["ap"]:
                atomic(model.state_dict(), best)
                state.update(ap=ap, stale=0)
            else:
                state["stale"] += 1
            log = dict(
                train_loss=total / len(train),
                val_ap=ap,
                lr_now=opt.param_groups[0]["lr"],
            )
            mlflow.log_metrics(log, step=epoch)
            state["history"].append(log)
            state.update(
                epoch=epoch + 1,
                model=model.state_dict(),
                opt=opt.state_dict(),
                sched=sched.state_dict(),
                scaler=scaler.state_dict(),
                elapsed=state["elapsed"] + time.perf_counter() - start,
            )
            atomic(state, last)
        model.load_state_dict(torch.load(best, map_location=device, weights_only=True))
        y, p = predict(model, validation, device)
        t = threshold(y, p)
        scores = metrics(y, p, t)
        mlflow.log_metrics(
            {k: v for k, v in scores.items() if isinstance(v, (int, float))}
            | dict(threshold=t, seconds=state["elapsed"])
        )
        curve(y, p, folder / "pr.png")
        for k in ("train_loss", "val_ap"):
            plt.plot([r[k] for r in state["history"]], label=k)
        plt.legend()
        plt.savefig(folder / "learning.png")
        plt.close()
        for file in [best, folder / "pr.png", folder / "learning.png"]:
            mlflow.log_artifact(str(file))
        info = dict(
            **scores,
            depth=depth,
            parameters=params,
            threshold=t,
            run=state["run"],
            seconds=state["elapsed"],
            by_category=breakdown(val, y, p, t),
            weights_sha=digest(best),
        )
        save(result, info)
        return info


def experiment(root, out, rows, config):
    stats = audit(rows)
    save(out / "manifest.json", rows)
    code = hashlib.sha256(
        b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))
    ).hexdigest()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = dict(
        **config,
        data_hash=digest(out / "manifest.json"),
        code=code,
        device=device,
        torch_version=str(torch.__version__),
    )
    key = out / "config.json"
    if key.exists() and json.loads(key.read_text()) != cfg:
        raise ValueError("Version mismatch. Use another output directory.")
    save(key, cfg)
    save(out / "audit.json", dict(**stats, sha256=cfg["data_hash"]))
    mlflow.set_tracking_uri((out / "mlruns").resolve().as_uri())
    mlflow.set_experiment("InspectIQ")
    train, val, test = (
        [r for r in rows if r["split"] == s] for s in ("train", "validation", "test")
    )
    plot(
        random.Random(cfg["seed"]).sample(train, min(8, len(train))),
        root,
        out / "contact.png",
    )
    plt.bar(
        ["Normal", "Defective"], [sum(r["label"] == k for r in train) for k in range(2)]
    )
    plt.savefig(out / "imbalance.png")
    plt.close()
    comparison = [fit(d, root, out, train, val, cfg, device) for d in (3, 4, 5)]
    save(out / "comparison.json", comparison)
    winner = max(comparison, key=lambda r: (r["f1"], r["recall"], -r["parameters"]))
    depth = winner["depth"]
    best = out / f"d{depth}" / "best.pt"
    if digest(best) != winner["weights_sha"]:
        raise ValueError("Checkpoint changed")
    lock = out / "locked.json"
    meta = dict(
        **PREP,
        depth=depth,
        widths=WIDTHS[:depth],
        threshold=winner["threshold"],
        categories=sorted({r["category"] for r in train}),
        version=winner["weights_sha"][:16],
        data_hash=cfg["data_hash"],
    )
    if lock.exists() and json.loads(lock.read_text()) != meta:
        raise ValueError("Winner already frozen")
    save(lock, meta)
    weights = torch.load(best, map_location="cpu", weights_only=True)
    model = CNN(depth).eval()
    model.load_state_dict(weights)
    cache = out / "test.npz"
    if not cache.exists():
        y, p = predict(
            model, DataLoader(Views(root, test), batch_size=cfg["batch"]), "cpu"
        )
        with cache.with_suffix(".tmp").open("wb") as f:
            np.savez(f, y=y, p=p)
        cache.with_suffix(".tmp").replace(cache)
    with np.load(cache) as f:
        y, p = f["y"], f["p"]
    t = meta["threshold"]
    curve(y, p, out / "test-pr.png")
    errors = [r for r, pred in zip(test, p >= t) if r["label"] != pred]
    save(out / "errors.json", errors)
    if errors:
        plot(errors, root, out / "errors.png")
    x = Views(root, val)[0][0][None]
    with torch.inference_mode():
        for _ in range(5):
            expected = model(x).sigmoid()
        start = time.perf_counter()
        for _ in range(30):
            model(x).sigmoid()
        latency = dict(
            device=platform.processor() or platform.machine(),
            threads=torch.get_num_threads(),
            batch=1,
            warmup=5,
            repeats=30,
            cpu_ms=(time.perf_counter() - start) * 1000 / 30,
        )
        scores = dict(
            **metrics(y, p, t), by_category=breakdown(test, y, p, t), latency=latency
        )
        save(out / "test.json", scores)
        bundle = out / "bundle.pt"
        atomic(
            dict(**meta, weights=weights, metrics=json.loads(json.dumps(scores))),
            bundle,
        )
        restored, _ = load(bundle)
        torch.testing.assert_close(restored(x).sigmoid(), expected, rtol=0, atol=0)
    return comparison
