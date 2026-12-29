import io
import zipfile

import numpy as np
import pytest
import torch
from PIL import Image

from src.inspectiq.data import audit, extract, label, specimen, split_rows, target_count
from src.inspectiq.inference import (
    CNN,
    PREP,
    clear,
    decode,
    download,
    inspect,
    load,
    report,
    summary,
    tensor,
)
from src.inspectiq.train import experiment, threshold

torch.set_num_threads(2)


def test_labels(tmp_path):
    p = tmp_path / "mask.png"
    Image.new("L", (4, 4), 255).save(p)
    assert label("OK", None) == 0 and label("AA", p) == 1
    for a, m in [("OK", p), ("AA", None), ("", None)]:
        with pytest.raises(ValueError):
            label(a, m)
    a, b = [specimen("pcb", f"NG/AA/S001/a_NG_C{i}_time.jpg") for i in (1, 2)]
    assert a[0] == b[0] and a[1] != b[1]
    assert a[0] != specimen("usb", "NG/AA/S001/a_NG_C1_time.jpg")[0]


def test_groups():
    rows = [
        dict(
            path=str(i),
            category="toy",
            specimen=str(i // 2),
            view=i % 2,
            original="train",
            label=i % 2,
            checksum=str(i),
        )
        for i in range(100)
    ]
    chosen = split_rows(rows, 80, 42)
    assert audit(chosen)["total"] == 80 and audit(chosen)["train"]["images"] == 56
    for field in ("specimen", "checksum"):
        broken = [r.copy() for r in chosen]
        broken[0][field] = broken[-1][field]
        with pytest.raises(ValueError):
            audit(broken)
    for n in (29999, 50001):
        with pytest.raises(ValueError):
            target_count(n)
    assert target_count(40000) == 40000


def test_traversal(tmp_path):
    p = tmp_path / "archive.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("../bad", "bad")
    with pytest.raises(ValueError):
        extract(p, tmp_path)


def test_transform():
    im = Image.new("L", (50, 30), 120)
    x = tensor(im)
    assert (
        x.shape == (3, 256, 256)
        and torch.equal(x, tensor(im))
        and not torch.equal(x, tensor(im, True))
    )


@pytest.mark.parametrize("depth", [3, 4, 5])
def test_model(depth, tmp_path):
    torch.manual_seed(42)
    m = CNN(depth).eval()
    im = Image.fromarray(
        np.random.default_rng(42).integers(256, size=(80, 120, 3), dtype=np.uint8)
    )
    x = tensor(im)[None]
    assert m(x).shape == (1,)
    b = dict(
        **PREP,
        depth=depth,
        weights=m.state_dict(),
        categories=["fixture"],
        threshold=0.5,
        version="fixture",
    )
    torch.save(b, tmp_path / "b.pt")
    other, meta = load(tmp_path / "b.pt")
    assert torch.equal(other(x), m(x))
    with torch.no_grad():
        m.head[-1].weight.fill_(1)
    row, overlay = inspect(m, meta, im, True)
    assert overlay.size == im.size and zipfile.is_zipfile(
        io.BytesIO(download(row, overlay))
    )
    with torch.no_grad():
        m.head[-1].weight.zero_()
    assert inspect(m, meta, im, True)[1] is None


def test_threshold():
    assert threshold([1, 0, 0, 1], [0.9, 0.8, 0.7, 0.6]) == 0.6


def test_ui():
    for raw in (b"", b"bad", b"a" * (10 * 1024**2 + 1)):
        with pytest.raises(ValueError):
            decode(raw)
    rows = [
        dict(filename=" =1", prediction="Normal"),
        dict(prediction="Defective"),
        dict(error="invalid"),
    ]
    assert summary(rows) == [2, 1, 1, 1] and "' =1" in report(rows).decode()
    s = dict(rows=rows, focus=1, signature="test")
    clear(s)
    assert not s


def test_smoke(tmp_path):
    rows = []
    for i in range(6):
        path = tmp_path / f"{i}.png"
        Image.new("RGB", (32, 32), (30 * i, 20, 80)).save(path)
        rows.append(
            dict(
                path=path.name,
                category="fixture",
                label=i % 2,
                split=["train", "validation", "test"][i // 2],
                original="fixture",
                specimen=str(i),
                view=1,
                checksum=str(i),
            )
        )
    config = dict(seed=42, batch=2, epochs=1, lr=0.001, patience=5)
    result = experiment(tmp_path, tmp_path, rows, config)
    assert len(result) == 3 and load(tmp_path / "bundle.pt")[1]["categories"] == [
        "fixture"
    ]
    assert experiment(tmp_path, tmp_path, rows, config) == result


def test_annotation_protocol(tmp_path):
    import json

    from src.inspectiq.data import collect

    ann = tmp_path / "realiad_jsons"
    ann.mkdir()
    base = tmp_path / "realiad_256" / "pcb"
    folder = base / "NG/AA/S0001"
    folder.mkdir(parents=True)
    records = []
    for view in [1, 2]:
        p = folder / f"pcb_0001_NG_C{view}_time.png"
        im = Image.fromarray(
            np.random.default_rng(view).integers(
                256, size=(256, 256, 3), dtype=np.uint8
            )
        )
        im.save(p)
        mask = folder / "mask.png"
        Image.new("L", (256, 256), 255).save(mask)
        records.append(
            dict(
                image_path=p.relative_to(base).as_posix(),
                anomaly_class="OK" if view == 1 else "AA",
                mask_path=None if view == 1 else mask.relative_to(base).as_posix(),
            )
        )
    (ann / "pcb.json").write_text(json.dumps(dict(train=[], test=records)))
    rows = collect(tmp_path, tmp_path)
    assert [r["label"] for r in rows] == [0, 1]
    assert rows[0]["specimen"] == rows[1]["specimen"]
