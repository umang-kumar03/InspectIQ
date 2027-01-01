import csv
import io

import numpy as np
import torch
from PIL import Image

from src.inspectiq.inference import CNN, inspect, report, review_warning, tensor


def test_advisories():
    a = np.full((256, 256, 3), 255, dtype=np.uint8)
    a[50:200, 50:200] = 30
    clean = Image.fromarray(a)
    assert not review_warning(clean, 0.9, 0.55)
    assert "close" in review_warning(clean, 0.54, 0.55)
    assert "framing" in review_warning(clean.resize((512, 256)), 0.9, 0.55)
    a[[0, 1, 2, 3, -1, -2, -3, -4]] = 160
    assert "background" in review_warning(Image.fromarray(a), 0.9968, 0.55)
    assert "detail" in review_warning(Image.new("RGB", (256, 256)), 0, 0.55)


def test_warning_preserves_score_and_export():
    m = CNN(3).eval()
    im = Image.new("RGB", (150, 300), "gray")
    meta = {"threshold": 0.5455108880996704, "version": "test"}
    row, _ = inspect(m, meta, im)
    with torch.no_grad():
        assert row["score"] == m(tensor(im)[None]).sigmoid().item()
    assert row["threshold"] == meta["threshold"]
    assert "unsupported" in row["warning"]
    exported = list(
        csv.DictReader(io.StringIO(report([row, {"error": "bad"}]).decode("utf-8-sig")))
    )
    assert exported[0]["warning"] == row["warning"]
    assert exported[1]["warning"] == ""
