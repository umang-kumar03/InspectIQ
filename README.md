# InspectIQ

**Automated industrial defect detection using deep convolutional neural networks**

Inspect one product view or a batch of up to 20 photos. A custom PyTorch classifier scores visible defects. Grad-CAM highlights regions that contributed to the defect logit. Streamlit serves the model on CPU.

**Status** · Engineering smoke tests use temporary synthetic fixtures. Real-IAD access was approved. Two matching data audits verified 40,000 unique eligible views from 9,397 specimen groups. See the verification record for counts. GPU training is pending; no model has been trained and no real accuracy or benchmark result is available. The app starts in preview mode without a bundle. No hosted deployment.

[Model card](docs/model-card.md) · [Checks and comparison](reports/verification.md) · [Interview notes](docs/interview.md) · [GPU notebook](notebooks/InspectIQ.ipynb)

## Start locally

Use Python 3.12, 64-bit Windows or Linux, from the repository root. Use a separate environment for GPU training. The inference requirements select CPU wheels.

**Linux**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

**Windows PowerShell**
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

Use port 8501 in a trusted environment. Place an authorized export at `artifacts/bundle.pt` or set `INSPECTIQ_BUNDLE` to its path. Upload JPEG or PNG files, at most 10 MB and 16 megapixels each. Single downloads a CSV and, when available, a heatmap in a ZIP. Batch exports per-file outcomes. Photos stay in session memory. Do not expose this development server to untrusted traffic.

## Training from scratch

Wang et al., [Real-IAD: A Real-World Multi-View Dataset for Benchmarking Versatile Industrial Anomaly Detection](https://realiad4ad.github.io/Real-IAD/), CVPR 2024. Respect **CC BY-NC-SA 4.0** (attribution, noncommercial use and share alike), gated access conditions and the pinned release terms. Review the downloaded license before use. Keep data, plots, manifests, checkpoints and exports private. Confirm permissions separately before any model distribution.

1. Sign in and accept the terms at https://huggingface.co/datasets/Real-IAD/Real-IAD. Use an authorized read token with the CLI below or supply HF_TOKEN securely in the environment. Never paste credentials into source. The Hub and its file storage endpoints must be reachable.
2. In a fresh Python 3.12 environment on a CUDA machine install training requirements. The free Colab option in `notebooks/InspectIQ.ipynb` uses Colab Secrets, local downloads and private Drive checkpoints. GPU availability varies.
3. Run from this directory. Use a dedicated private data root. Keep the same absolute paths across restarts.

```bash
python -m pip install -r requirements-train.txt
hf auth login
python -m scripts.pipeline
```

The last command orchestrates all stages. To review the schema and split before spending GPU time, use the following two commands in sequence.

```bash
python -m scripts.pipeline --audit-only --target 40000
python -m scripts.pipeline --target 40000
```

For existing data place the 40-character Hub commit in `data/revision.txt`, use one extracted `realiad_jsons/<category>.json` protocol and `data/realiad_256/<category>/{OK,NG}` (or category directories directly under data). Then run:

```bash
python -m scripts.pipeline --local --root data --out private
mlflow ui --backend-store-uri ./private/mlruns --host 127.0.0.1 --port 5000
```

Set `--batch 8` for all three if needed, starting in a new output directory. Rerun the same command to reuse pinned downloads, recheck the manifest, resume epoch checkpoints and reuse saved validation and locked test predictions. A different revision needs a new data root. Changes to configuration, device, code or manifest require a fresh output directory. Keep the held-out set sealed after evaluation.

```mermaid
flowchart LR
  A[Real-IAD 256] --> B[Decode and check view labels]
  B --> C[Deduplicate and group specimens]
  C --> D[Train CNNs with 3, 4 and 5 blocks]
  D --> E[Validation AP and F1]
  E --> F[Freeze winner and threshold]
  F --> G[Held-out evaluation]
  G --> H[Private bundle and Streamlit]
```

**Audit before interpreting results.** Check `data/downloads.json` separately from `private/audit.json`. Inspect `protocol.json`, `exclusions.json` and `manifest.json` under private. Compare several multi-camera examples to the pinned release and confirm specimen numbering restarts within each acquisition directory. The parser follows the [public loader layout](https://github.com/open-edge-platform/anomalib/blob/main/src/anomalib/data/datasets/image/realiad.py). The authenticated download reproduced the recorded manifest SHA-256. The dataset README specifies research use only. Stop if view annotations, mask conventions, resolution or physical IDs differ. Never report official benchmark scores from this custom split. See the model card for assumptions.

## Verification and packaging

From the CPU app environment:

```bash
python -m pip install -r requirements-train.txt
python -m pytest -q
docker build -t inspectiq .
docker run --rm -p 127.0.0.1:8501:8501 inspectiq
```

For inference, stop the preview container and mount the directory containing the verified export read-only. Give UID 10001 read access to this file only. In Bash:

```bash
mkdir -p artifacts
cp private/bundle.pt artifacts/bundle.pt
docker run --rm -p 127.0.0.1:8501:8501 -v "$PWD/artifacts:/app/artifacts:ro" inspectiq
```

In another terminal use `curl -fsS http://127.0.0.1:8501/_stcore/health`. A healthy server can still be in preview mode.

**Community Cloud** · Choose [this repository](https://github.com/umang-kumar03/InspectIQ), branch `main`, entry point `app.py`, Python 3.12. Use a private app with authorized viewers. If permitted, supply a short-lived HTTPS signed URL to the bundle as top-level secret `BUNDLE_URL` and its independently verified lowercase SHA-256 as `BUNDLE_SHA256`. Compute it locally with `sha256sum artifacts/bundle.pt`. Never put links or credentials in Git. The app verifies up to 32 MiB in memory. No dataset or training job is needed at startup.

## Repository map

| Path | Role |
|---|---|
| app.py, .streamlit | Single and batch interface |
| src/inspectiq/inference.py | CNN, preprocessing, Grad-CAM, validation and exports |
| src/inspectiq/data.py | Pinned acquisition, auditing and grouped selection |
| src/inspectiq/train.py | Training, MLflow, model selection and evaluation |
| configs, scripts, notebooks | Defaults, command-line pipeline and Colab |
| tests, reports, docs | Offline checks, evidence and interpretation |
