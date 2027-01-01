"""Private, frozen model diagnostics. No access to test rows or training routines."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from scipy.ndimage import binary_propagation

from src.inspectiq.inference import decode, load, tensor

root = Path("private/diagnostics")
rng = np.random.default_rng(138)


def group(r):
    return int(hashlib.sha256(r["specimen"].encode()).hexdigest(), 16) % 2


def select(g, n, category=None):
    return rng.choice(
        [
            r
            for r in rows
            if group(r) == g and (not category or r["category"] == category)
        ],
        n,
        replace=False,
    ).tolist()


def read(r):
    return decode(Path("data", r["path"]).read_bytes())


@torch.inference_mode()
def predict(images):
    return torch.cat(
        [
            model(torch.stack([tensor(i) for i in images[k : k + 12]]))
            for k in range(0, len(images), 12)
        ]
    ).numpy()


def save(name, images):
    p = predict(images)
    np.save(root / (name + ".npy"), p)
    print(name, len(p), flush=True)


def isolate(im, scale=False):
    a = np.array(im, dtype=float)
    frame = np.ones(a.shape[:2], bool)
    frame[4:-4, 4:-4] = False
    near = np.max(abs(a - np.median(a[frame], axis=0)), axis=2) < 22
    bg = binary_propagation(frame & near, mask=near)
    a[bg] = 255
    out = Image.fromarray(a.astype("uint8"))
    box = Image.fromarray(~bg).getbbox()
    if scale and box:
        out = ImageOps.pad(out.crop(box), (224, 224), color="white")
        out = ImageOps.expand(out, 16, "white")
    return out


def stress():
    sample = select(1, 80, "usb")
    (root / "usb.json").write_text(json.dumps(sample))
    ims = [read(r) for r in sample]
    gray = []
    for im in ims:
        a = np.array(im)
        white = a.min(2) >= 245
        seed = white.copy()
        seed[1:-1, 1:-1] = False
        a[binary_propagation(seed, mask=white)] = 160
        gray.append(Image.fromarray(a))
    wide = [ImageOps.expand(i, (64, 0), "white") for i in ims]
    small = [ImageOps.expand(i.resize((180, 180)), 38, "white") for i in ims]
    for name, images in {
        "original": ims,
        "gray": gray,
        "isolated": list(map(isolate, gray)),
        "clean_iso": list(map(isolate, ims)),
        "wide": wide,
        "pad": [ImageOps.pad(i, (256, 256), color="white") for i in wide],
        "small": small,
        "scaled": [isolate(i, True) for i in small],
        "upright": [isolate(i, True) for i in ims],
        "rotated": [i.rotate(90) for i in ims],
        "align": [
            i.rotate(90)
            if (b := ImageOps.invert(isolate(i)).getbbox())
            and b[3] - b[1] > b[2] - b[0]
            else i
            for i in [im.rotate(90) for im in ims]
        ],
    }.items():
        save(name, images)


def external():
    for name in ("fresh", "wood"):
        if not (root / (name + ".json")).exists():
            continue
        samples = json.loads((root / (name + ".json")).read_text())
        images = [decode((root / f).read_bytes()) for f, _, _ in samples]
        save(name, images)
        if name == "fresh":
            save("external_iso", [isolate(i) for i in images])
            save("external_scale", [isolate(i, True) for i in images])


def evaluate():
    from scipy.optimize import minimize
    from scipy.special import expit
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        log_loss,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    from src.inspectiq.inference import review_warning

    def logits(name):
        return np.load(root / (name + ".npy")).astype(float)

    def cases(name):
        return json.loads((root / (name + ".json")).read_text())

    def labels(name):
        return np.array(
            [
                r["label"] if isinstance(r, dict) else int(r[1] != "good")
                for r in cases(name)
            ]
        )

    assert not {r["specimen"] for r in cases("fit")} & {
        r["specimen"] for r in cases("check")
    }
    z = logits("fit")
    yfit = labels("fit")
    opt = minimize(
        lambda ab: np.mean(
            np.logaddexp(0, ab[0] * z + ab[1]) - yfit * (ab[0] * z + ab[1])
        ),
        [1.0, 0.0],
        bounds=[(0.001, None), (None, None)],
    )
    assert opt.success
    a, b = opt.x
    print("Calibration", a, b)
    print("case n positive accuracy precision recall F1 AUC FPR Brier log_loss ECE")
    t = meta["threshold"]

    def metrics(name, y, p):
        pred = p >= t
        bins = np.minimum((10 * p).astype(int), 9)
        ece = sum(abs((p[bins == j] - y[bins == j]).sum()) for j in range(10)) / len(y)
        print(
            name,
            len(y),
            int(y.sum()),
            *(
                f"{x:.4f}"
                for x in (
                    accuracy_score(y, pred),
                    precision_score(y, pred, zero_division=0),
                    recall_score(y, pred),
                    f1_score(y, pred),
                    roc_auc_score(y, p),
                    pred[y == 0].mean(),
                    np.mean((p - y) ** 2),
                    log_loss(y, p),
                    ece,
                )
            ),
            flush=True,
        )

    for name in ("check", "fresh", "wood"):
        if name != "check" and not (root / (name + ".json")).exists():
            continue
        y = labels(name)
        z = logits(name)
        p = expit(z)
        metrics(name, y, p)
        metrics(name + "_Platt", y, expit(a * z + b))
        images = [
            read(r) if isinstance(r, dict) else decode((root / r[0]).read_bytes())
            for r in cases(name)
        ]
        messages = [review_warning(i, s, t) for i, s in zip(images, p)]
        for key in ["unsupported", "close", ""]:
            mask = np.array([key in m and bool(m) for m in messages])
            print(
                name,
                key,
                mask.sum(),
                ((p >= t) != y)[mask].sum(),
                "errors flagged of",
                ((p >= t) != y).sum(),
            )
            if key == "" and len(np.unique(y[~mask])) == 2:
                metrics(name + "_unflagged", y[~mask], p[~mask])
    for name in ("external_iso", "external_scale"):
        if (root / "fresh.json").exists():
            metrics(name, labels("fresh"), expit(logits(name)))
    for name in [
        "original",
        "gray",
        "isolated",
        "clean_iso",
        "wide",
        "pad",
        "small",
        "scaled",
        "upright",
        "rotated",
        "align",
    ]:
        metrics(name, labels("usb"), expit(logits(name)))


if __name__ == "__main__":
    rows = [
        r
        for r in json.loads(Path("private/manifest.json").read_text())
        if r["split"] == "validation"
    ]
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    model, meta = load("artifacts/bundle.pt")
    for g, name in enumerate(["fit", "check"]):
        sample = select(g, 800)
        (root / (name + ".json")).write_text(json.dumps(sample))
        save(name, [read(r) for r in sample])

    stress()
    external()
    evaluate()
