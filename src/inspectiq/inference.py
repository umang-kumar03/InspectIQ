import csv
import io
import zipfile

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

SIZE = 256
WIDTHS = [32, 64, 128, 192, 256]
PREP = dict(size=SIZE, normalization="RGB / 255", labels=["Normal", "Defective"])


class CNN(nn.Module):
    def __init__(self, depth):
        super().__init__()
        if depth not in (3, 4, 5):
            raise ValueError("Unsupported depth")
        layers = []
        channels = 3
        for width in WIDTHS[:depth]:
            layers.extend(
                [
                    nn.Conv2d(channels, width, 3, padding=1),
                    nn.BatchNorm2d(width),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
            channels = width
        self.features = nn.Sequential(*layers[:-1])
        self.head = nn.Sequential(
            layers[-1],
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(channels, 1),
        )

    def forward(self, x):
        return self.head(self.features(x)).flatten()


def tensor(image, train=False):
    image = image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
    if train:
        x = (x * (0.95 + 0.1 * torch.rand(()))).clamp(0, 1)
    return x


def decode(raw):
    if not raw or len(raw) > 10 * 1024**2:
        raise ValueError("Expected a file up to 10 MB")
    try:
        with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG"]) as im:
            if im.width * im.height > 16_000_000 or getattr(im, "n_frames", 1) != 1:
                raise ValueError("Expected one image up to 16 MP")
            im.verify()
        with Image.open(io.BytesIO(raw)) as im:
            return ImageOps.exif_transpose(im).convert("RGB")
    except (OSError, SyntaxError, Image.DecompressionBombError, KeyError) as e:
        raise ValueError("Invalid JPEG or PNG") from e


def load(path):
    b = torch.load(path, map_location="cpu", weights_only=True)
    if (
        any(b.get(k) != v for k, v in PREP.items())
        or not 0 <= b["threshold"] <= 1
        or not b["categories"]
        or not b["version"]
    ):
        raise ValueError("Invalid bundle")
    m = CNN(b["depth"])
    m.load_state_dict(b.pop("weights"))
    return m.eval(), b


def review_warning(image, score, threshold):
    """Advisory capture checks for this release. Never alters the model input."""
    preview = np.asarray(image.convert("RGB").resize((64, 64)))
    rim = preview[[0, -1]]
    reasons = []
    if min(image.size) < 128:
        reasons.append("low resolution")
    if max(image.size) > 1.2 * min(image.size):
        reasons.append("non-square framing")
    if preview.std() < 20:
        reasons.append("little visible detail")
    if 32 < rim.mean() < 245 or rim.std() > 60:
        reasons.append("unfamiliar background")
    messages = []
    if reasons:
        messages.append(
            "Potentially unsupported image ("
            + ", ".join(reasons)
            + "). Retake a square, centered view on the part’s usual plain background."
        )
    if abs(score - threshold) <= 0.10:
        messages.append("Score close to the decision threshold. Check another view.")
    return " ".join(messages)


def inspect(model, meta, image, cam=False):
    # Local graph only. No shared hooks or parameter gradients.
    with torch.set_grad_enabled(cam):
        a = model.features(tensor(image)[None])
        logit = model.head(a)[0, 0]
        score = logit.detach().sigmoid().item()
        if not np.isfinite(score):
            raise ValueError("Invalid score")
        row = dict(
            prediction=PREP["labels"][int(score >= meta["threshold"])],
            score=score,
            threshold=meta["threshold"],
            version=meta["version"],
            warning=review_warning(image, score, meta["threshold"]),
        )
        if not cam:
            return row, None
        grad = torch.autograd.grad(logit, a)[0]
        heat = (grad.mean((2, 3), keepdim=True) * a).sum(1).relu().detach()[0]
        span = heat.max() - heat.min()
        if not torch.isfinite(span) or span < 1e-7:
            return row, None
        h = ((heat - heat.min()) / span).numpy()
        colors = np.stack(
            [
                np.interp(h, [0, 0.35, 0.7, 1], v)
                for v in ([15, 0, 255, 255], [65, 220, 230, 20], [240, 215, 0, 10])
            ],
            2,
        )
        overlay = Image.fromarray(colors.astype("uint8")).resize(
            image.size, Image.Resampling.BILINEAR
        )
        return row, Image.blend(image.convert("RGB"), overlay, 0.45)


def report(rows):
    out = io.StringIO()
    writer = csv.DictWriter(
        out,
        ["filename", "prediction", "score", "threshold", "version", "error", "warning"],
    )
    writer.writeheader()
    for row in rows:

        def safe(x):
            return (
                "'" + x
                if isinstance(x, str)
                and x.lstrip().startswith(("=", "+", "-", "@", "＝", "＋", "－", "＠"))
                else x
            )

        writer.writerow({k: safe(v) for k, v in row.items()})
    return out.getvalue().encode("utf-8-sig")


def download(row, overlay):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("result.csv", report([row]))
        if overlay is not None:
            with z.open("grad-cam.png", "w") as fp:
                overlay.save(fp, "PNG")
    return out.getvalue()


def summary(rows):
    return [
        sum(bool(r.get("prediction")) for r in rows),
        *[sum(r.get("prediction") == v for r in rows) for v in PREP["labels"]],
        sum(bool(r.get("error")) for r in rows),
    ]


def clear(state):
    for key in ("rows", "focus", "signature"):
        state.pop(key, None)
