"""Private Real-IAD acquisition and supervised split."""

import hashlib
import json
import random
import re
import shutil
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from .inference import tensor

REPO = "Real-IAD/Real-IAD"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(p, data):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2))
    tmp.replace(p)


def under(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Unsafe path")
    return path


def extract(archive, root):
    marker = root / (archive.name + ".done")
    if marker.exists() and marker.read_text() == digest(archive):
        return
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            p = under(root, item.filename)
            if item.is_dir():
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(p.suffix + ".partial")
            with z.open(item) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            tmp.replace(p)
    marker.write_text(digest(archive))


def acquire(root, cfg, revision=None, minimum=0):
    from huggingface_hub import HfApi, hf_hub_download

    pin = root / "revision.txt"
    api = HfApi()
    sha = (
        pin.read_text().strip()
        if pin.exists()
        else api.dataset_info(REPO, revision=revision).sha
    )
    if revision and revision != sha:
        raise ValueError("Use a fresh root for another revision")
    pin.write_text(sha)
    files = api.list_repo_files(REPO, repo_type="dataset", revision=sha)

    def get(name):
        for attempt in range(3):
            try:
                p = Path(
                    hf_hub_download(
                        REPO,
                        name,
                        repo_type="dataset",
                        revision=sha,
                        local_dir=root / "downloads",
                    )
                )
                if p.suffix == ".zip":
                    extract(p, root)
                return
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)

    for name in files:
        if Path(name).name.lower() in (
            "readme.txt",
            "license",
            "license.txt",
            "license.md",
            "readme.md",
        ):
            get(name)
    get(next(n for n in files if Path(n).name == "realiad_jsons.zip"))
    archives = {
        Path(n).stem: n
        for n in files
        if n.startswith("realiad_256/") and n.endswith(".zip")
    }
    cats = sorted(
        archives,
        key=lambda c: cfg["categories"].index(c) if c in cfg["categories"] else 999,
    )
    total = 0
    for cat in cats:
        if cat not in annotations(root):
            continue
        get(archives[cat])
        obj = json.loads(annotations(root)[cat].read_text())
        total += sum(len(obj[s]) for s in ("train", "test"))
        if total >= max(minimum, cfg["target"] * 1.18):
            break
    save(
        root / "downloads.json",
        {
            "revision": sha,
            "archives": [
                str(p.relative_to(root)) for p in (root / "downloads").rglob("*.zip")
            ],
            "annotation_count": total,
        },
    )


def annotations(root):
    files = {}
    for p in sorted(root.rglob("realiad_jsons/*.json")):
        if p.stem in files:
            raise ValueError("Ambiguous protocol")
        files[p.stem] = p
    return files


def specimen(cat, path):
    parts = Path(path).parts
    sample = parts[-2]
    camera = re.search(r"(?:^|_)C([1-5])(?:_|\.)", parts[-1], re.I)
    if (
        not re.fullmatch(r"S\d+", sample, re.I)
        or not camera
        or not any(x in ("OK", "NG") for x in parts)
    ):
        raise ValueError("Unverified specimen layout")
    # Preserve acquisition namespace including NG subtype when numbering restarts.
    start = next(i for i, x in enumerate(parts) if x in ("OK", "NG"))
    return "/".join((cat, *parts[start:-1])), camera[1]


def label(annotation, mask):
    if (
        not isinstance(annotation, str)
        or not annotation.strip()
        or annotation.lower() in ("unknown", "none", "null", "ng", "na", "?")
    ):
        raise ValueError("Unresolved annotation")
    y = int(annotation != "OK")
    if mask is not None:
        with Image.open(mask) as im:
            if bool(im.convert("L").getbbox()) != bool(y):
                raise ValueError("Mask conflict")
    elif y:
        raise ValueError("Unconfirmed anomaly")
    return y


def locate(base, cat, name):
    rel = Path(name)
    if rel.parts[0] == cat:
        rel = Path(*rel.parts[1:])
    return under(base, rel)


def collect(root, out):
    rows = []
    seen = set()
    buckets = defaultdict(list)
    excluded = []
    original = Counter()
    samples = {}
    for cat, file in annotations(root).items():
        bases = [
            d
            for d in (
                root / "realiad_256" / cat,
                root / cat,
                root / "realiad_256" / cat / cat,
                root / cat / cat,
            )
            if (d / "NG").is_dir() or (d / "OK").is_dir()
        ]
        if not bases:
            continue
        if len(bases) > 1:
            raise ValueError("Ambiguous resolution")
        base = bases[0]
        obj = json.loads(file.read_text())
        for split in ("train", "test"):
            for record in obj[split]:
                name = record["image_path"]
                annotation = record["anomaly_class"]
                original[f"{split}/{annotation}"] += 1
                sid, view = specimen(cat, name)
                p = locate(base, cat, name)
                mask = (
                    locate(base, cat, record["mask_path"])
                    if record.get("mask_path")
                    else None
                )
                samples.setdefault((cat, view), record)
                try:
                    y = label(annotation, mask)
                    with Image.open(p) as im:
                        rgb = im.convert("RGB")
                        if max(rgb.size) > 512 or "mask" in p.stem.lower():
                            raise ValueError("Unexpected input")
                        checksum = hashlib.sha256(rgb.tobytes()).hexdigest()
                        if checksum in seen:
                            raise ValueError("Duplicate pixels")
                        small = np.array(rgb.convert("L").resize((17, 16)), dtype=int)
                        h = int.from_bytes(
                            np.packbits(small[:, 1:] > small[:, :-1]).tobytes()
                        )
                        keys = [
                            (j, (h >> (64 * j)) & ((1 << 64) - 1)) for j in range(4)
                        ]
                        if any(
                            (h ^ other).bit_count() <= 3
                            for k in keys
                            for other in buckets[k]
                        ):
                            raise ValueError("Near duplicate")
                        for k in keys:
                            buckets[k].append(h)
                        seen.add(checksum)
                    rows.append(
                        dict(
                            path=p.relative_to(root).as_posix(),
                            category=cat,
                            specimen=sid,
                            view=view,
                            original=split,
                            annotation=annotation,
                            label=y,
                            defect=annotation if y else None,
                            mask=mask.relative_to(root).as_posix() if mask else None,
                            checksum=checksum,
                            size=rgb.size,
                        )
                    )
                except (OSError, ValueError) as e:
                    excluded.append([name, str(e)])
    save(out / "exclusions.json", excluded)
    save(
        out / "protocol.json",
        dict(
            original=original,
            examples=list(samples.values()),
            exclusions=Counter(e for _, e in excluded),
        ),
    )
    return rows


def target_count(n):
    if not 30000 <= n <= 50000:
        raise ValueError("Target must be 30000–50000")
    return n


def split_rows(rows, target, seed):
    groups = defaultdict(list)
    for r in rows:
        groups[r["specimen"]].append(r)
    if (
        not groups
        or not any(len(g) > 1 for g in groups.values())
        or any(len(set(r["view"] for r in g)) != len(g) for g in groups.values())
    ):
        raise ValueError("Check multi-view identity")
    rng = random.Random(seed)
    pool = list(groups.values())
    rng.shuffle(pool)
    # Bounded subset sum over group sizes with bitsets and predecessor tracing.
    reachable = 1
    history = []
    for g in pool:
        history.append(reachable)
        reachable |= reachable << len(g)
        if reachable >> target & 1:
            break
    n = min(
        (
            i
            for i in range(min(len(rows), target + 5) + 1)
            if reachable >> i & 1 and (target < 30000 or 30000 <= i <= 50000)
        ),
        key=lambda i: abs(i - target),
        default=0,
    )
    if n < target - 4:
        raise ValueError("Insufficient decoded groups. Add more category archives.")
    strata = defaultdict(list)
    for i in reversed(range(len(history))):
        if history[i] >> n & 1:
            continue
        g = pool[i]
        n -= len(g)
        strata[g[0]["category"], len(g), sum(r["label"] for r in g)].append(g)
    selected = []
    for groups in strata.values():
        rng.shuffle(groups)
        for i, g in enumerate(groups):
            split = (
                "train"
                if i < round(0.7 * len(groups))
                else "validation"
                if i < round(0.85 * len(groups))
                else "test"
            )
            selected.extend(dict(r, split=split) for r in g)
    audit(selected)
    return selected


def audit(rows):
    for key in ("checksum", "path"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError("Duplicate " + key)
    ids = {}
    for r in rows:
        if ids.setdefault(r["specimen"], r["split"]) != r["split"]:
            raise ValueError("Specimen leakage")
    result = {"total": len(rows), "specimens": len(ids)}
    for split in ("train", "validation", "test"):
        part = [r for r in rows if r["split"] == split]
        if {r["label"] for r in part} != {0, 1}:
            raise ValueError("Missing class")
        result[split] = {
            k: Counter(r[k] for r in part)
            for k in ("category", "label", "view", "original")
        }
        result[split].update(
            images=len(part), specimens=len({r["specimen"] for r in part})
        )
    return result


class Views(Dataset):
    def __init__(self, root, rows, train=False):
        self.root, self.rows, self.train = root, rows, train

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        with Image.open(under(self.root, r["path"])) as im:
            return tensor(im, self.train), float(r["label"])
