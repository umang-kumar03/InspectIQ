import hashlib
import io
import os
from pathlib import Path
import streamlit as st
import torch
from src.inspectiq.inference import (
    clear,
    decode,
    download,
    inspect,
    load,
    report,
    summary,
)

st.set_page_config(page_title="InspectIQ", layout="wide")
st.markdown(
    """<style>
header,footer{display:none!important}
.stMainBlockContainer{padding:0 3vw 3rem;max-width:1440px}
.brand{background:white;padding:16px 3vw;margin:0 -3vw 12px;font-size:26px;font-weight:750;letter-spacing:-1px;box-shadow:0 2px 8px #142e5810;display:flex;align-items:center;gap:11px}
.brand svg{width:35px}
h1{letter-spacing:-1.6px!important;font-size:clamp(32px,4vw,48px)!important;padding:0!important}
[data-testid=stVerticalBlockBorderWrapper], [data-testid=stFileUploaderDropzone]{border-color:#cad4e7}
[data-testid=stVerticalBlockBorderWrapper]:has(>div>div>.card),.st-key-result,.st-key-controls,[class*=st-key-tile]{background:white;border-radius:12px}
[data-testid=stImage] img{border-radius:12px;max-height:52vh;object-fit:contain;background:#e5eaf4}
[data-testid=stImageCaption]{font-weight:600;color:#47546f;font-size:17px}
.stButton button,.stDownloadButton button{min-height:46px;font-weight:600;border-radius:7px}
.stDownloadButton button{background:white;color:#003de6;border:1px solid #bfcbe2}
[data-testid=stFileUploaderDropzone] button{font-size:0;color:#003de6}
[data-testid=stFileUploaderDropzone] button:after{content:var(--choose);font-size:16px;font-weight:600}
.verdict{font-size:24px;font-weight:750}
.empty{height:clamp(180px,26vw,350px);border:1px dashed #b9c7df;background:#ffffff99;color:#526380;border-radius:12px;display:grid;place-items:center;text-align:center}
</style><div class="brand"><svg viewBox="0 0 40 40"><g fill="#0043f6">"""
    + "".join(
        f'<path transform="rotate({i * 60} 20 20)" d="M10 3H29L23 13H4Z"/>'
        for i in range(6)
    )
    + "</g></svg>InspectIQ</div>",
    unsafe_allow_html=True,
)


# The weights stay private. Pin the reviewed Colab export by default.
RELEASE_SHA256 = "207105096343c36f301a96e0b1077da15c82d27a76d858be08feff2757493fad"


@st.cache_resource
def resource(path, expected, modified=None):
    torch.set_num_threads(2)
    if path == "remote":
        import urllib.request

        url = os.environ["BUNDLE_URL"]
        if not url.startswith("https://"):
            raise ValueError("HTTPS required")
        with urllib.request.urlopen(url, timeout=25) as response:
            blob = response.read(32 * 1024**2 + 1)
            if (
                not response.url.startswith("https://")
                or len(blob) > 32 * 1024**2
                or hashlib.sha256(blob).hexdigest() != expected
            ):
                raise ValueError("Bundle integrity failure")
        return load(io.BytesIO(blob))
    blob = Path(path).read_bytes()
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError("Unexpected local bundle SHA-256")
    return load(io.BytesIO(blob))


path = Path(os.getenv("INSPECTIQ_BUNDLE", "artifacts/bundle.pt"))
s = st.session_state
s.setdefault("counter", 0)
model = None
stamp = None
expected = os.getenv("BUNDLE_SHA256", RELEASE_SHA256)
if path.is_file():
    try:
        stamp = (expected, path.stat().st_mtime_ns)
        model, meta = resource(str(path), *stamp)
    except Exception:
        st.error("Bundle verification failed. Check the file and BUNDLE_SHA256.")
elif os.getenv("BUNDLE_URL"):
    try:
        stamp = expected
        model, meta = resource("remote", stamp)
    except Exception:
        st.error("Could not verify the configured private bundle.")
nav, reset = st.columns([5, 1])
mode = (
    nav.segmented_control(
        "Mode",
        ["Single", "Batch"],
        default="Single",
        selection_mode="single",
        label_visibility="collapsed",
    )
    or "Single"
)
if reset.button("Reset", use_container_width=True):
    clear(s)
    s.counter += 1
batch = mode == "Batch"
st.title("Inspect a batch" if batch else "Inspect a product")
st.write(
    "Check up to 20 photos for visible defects."
    if batch
    else "Check a single part for visible defects."
)
if not model:
    st.info(
        "Setup required · Add a trained InspectIQ bundle at artifacts/bundle.pt to enable inspection. You can still preview images."
    )
else:
    st.caption(
        f"{meta['depth']}-block CNN · Supported products · "
        + ", ".join(meta["categories"])
    )
st.markdown(
    "<style>:root{--choose:'"
    + ("Add images" if batch else "Change image")
    + "';}</style>",
    unsafe_allow_html=True,
)
with st.container(border=True, key="controls"):
    cols = st.columns([3, 1, 1] if batch else [4, 1], vertical_alignment="center")
    files = cols[0].file_uploader(
        "Add images" if batch else "Change image",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=batch,
        key=f"{mode}{s.counter}",
        label_visibility="collapsed",
    )
    files = files if batch else ([files] if files else [])
    if len(files) > 20:
        st.error("Remove files to stay within the 20-image limit.")
        files = []
    sig = (
        mode,
        stamp,
        tuple((f.name, hashlib.sha256(f.getbuffer()).digest()) for f in files),
    )
    if sig != s.get("signature"):
        clear(s)
        s.signature = sig
    run = cols[1].button(
        "Inspect batch" if batch else "Run inspection",
        type="primary",
        disabled=not (files and model),
        use_container_width=True,
    )
    if run:
        s.rows = []
        s.pop("focus", None)
        with st.spinner("Inspecting…"):
            for f in files:
                row = dict(
                    filename=f.name,
                    version=meta["version"],
                    threshold=meta["threshold"],
                )
                try:
                    row.update(inspect(model, meta, decode(f.getvalue()))[0])
                except Exception:
                    row["error"] = (
                        "Unable to inspect. Check JPEG or PNG, 10 MB and 16 MP limits."
                    )
                s.rows.append(row)
    rows = s.get("rows", [])
    if batch:
        cols[2].download_button(
            "Export CSV",
            report(rows),
            "inspection.csv",
            "text/csv",
            disabled=not rows,
            use_container_width=True,
        )


def panel(label):
    st.markdown(f'<div class="empty">{label}</div>', unsafe_allow_html=True)


def verdict(row):
    if row.get("warning"):
        st.warning("Manual review recommended. " + row["warning"])
        st.caption("Raw model prediction")
    bad = row["prediction"] == "Defective"
    st.markdown(
        f'<div class="verdict" style="color:{"#c93242" if bad else "#08785e"}">{"⚠" if bad else "✓"} {row["prediction"]}</div>',
        unsafe_allow_html=True,
    )


def preview(f):
    try:
        return decode(f.getvalue())
    except Exception:
        st.error("Use a valid JPEG or PNG up to 10 MB and 16 MP.")


def explain(im):
    _, overlay = inspect(model, meta, im, True)
    if overlay is None:
        panel("Grad-CAM unavailable · weak or flat activation")
    else:
        st.image(overlay, caption="Grad-CAM overlay", use_container_width=True)
    return overlay


if batch:
    if rows:
        for col, label, count in zip(
            st.columns(4), ["Valid", "Normal", "Defective", "Failed"], summary(rows)
        ):
            col.metric(label, count)
    if not files:
        panel("Add JPEG or PNG images to begin")
    for i, f in enumerate(files):
        if i % 3 == 0:
            grid = st.columns(3)
        with grid[i % 3].container(border=True, key=f"tile{i}"):
            st.text(f.name)
            im = preview(f)
            if im:
                im.thumbnail((720, 720))
                st.image(im, use_container_width=True)
            if rows and "prediction" in rows[i]:
                verdict(rows[i])
                st.caption(
                    f"Score {rows[i]['score']:.4f} · Threshold {rows[i]['threshold']:.4f}"
                )
                if st.button("View Grad-CAM", key=f"cam{i}"):
                    s.focus = i
                if s.get("focus") == i:
                    explain(decode(f.getvalue()))
            elif rows:
                st.write("Failed")
else:
    left, right = st.columns(2)
    with left:
        im = preview(files[0]) if files else None
        if im:
            st.image(im, caption="Original image", use_container_width=True)
        else:
            panel("Original image")
    with right:
        if rows and "prediction" in rows[0]:
            overlay = explain(im)
        else:
            panel("Grad-CAM overlay")
    if rows and "prediction" in rows[0]:
        row = rows[0]
        with st.container(border=True, key="result"):
            a, b, c = st.columns([2, 4, 2], vertical_alignment="center")
            with a:
                verdict(row)
            b.write(
                f"Defect score **{row['score']:.4f}** · Threshold **{row['threshold']:.4f}**"
            )
            b.progress(row["score"])
            c.download_button(
                "Download result",
                download(row, overlay),
                "inspection.zip",
                "application/zip",
                use_container_width=True,
            )
    elif rows:
        st.error(rows[0]["error"])
st.caption(
    "JPEG or PNG · 10 MB and 16 MP per image. Unfamiliar products or views may give unreliable results. A normal view cannot certify the whole part."
)
st.caption(
    "Capture checks cannot verify product identity or detect every unfamiliar scene. Even extreme scores need visual confirmation. The score is a sigmoid output, not a calibrated probability. Warmer regions influenced the defect score. Grad-CAM is approximate."
)
