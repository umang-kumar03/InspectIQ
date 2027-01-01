# InspectIQ

**Automated industrial defect detection using deep convolutional neural networks**

Inspect one product view or a batch of up to 20 photos. A custom PyTorch classifier scores visible defects. Grad-CAM highlights regions that contributed to the defect logit. Streamlit serves the model on CPU.

## Verified Real-IAD results

The **5-block CNN** achieved **82.04% accuracy** and **76.82% defect F1** on 5,992 held-out views. This is a custom supervised experiment across 10 product categories. The split keeps all views of each physical specimen together. Across 9,397 specimens, 27,979 views went to training and 6,029 to validation.

| CNN | Parameters | Validation AP | Validation F1 | Recall | Threshold |
|---|---:|---:|---:|---:|---:|
| 3 blocks | 93,825 | 70.07% | 63.61% | 84.39% | 0.4166 |
| 4 blocks | 315,649 | 83.41% | 75.16% | 81.65% | 0.4439 |
| **5 blocks** | **758,849** | **84.76%** | **77.23%** | **78.20%** | **0.5455** |

The 5-block model had the highest validation defect F1. The 3-block model caught more defective views on validation but raised 1,857 false alarms, compared with 558 for the selected model. The exported bundle retains the full validation cutoff.

| Test metric | Value |
|---|---:|
| Accuracy | 82.04% |
| ROC-AUC | 89.85% |
| Precision | 75.23% |
| Recall | 78.48% |
| Defect F1 | 76.82% |
| Macro F1 | 81.08% |
| Average precision | 84.22% |
| Mean CPU forward pass | 46.21 ms |

Of 2,272 defective views, the model flagged 1,783 and missed 489. It incorrectly flagged 587 of 3,720 normal views. Human review remains important. The latency comes from the Colab x86_64 CPU benchmark with four threads, batch size one, five warm-ups and 30 timed forwards. It excludes image decoding, Grad-CAM and UI overhead.

Private research deployment requires the trained bundle. A fresh clone opens in preview mode until an authorized bundle is supplied. No restricted data or weights are distributed in this repository.

[Robustness evaluation](docs/robustness.md) · Capture and uncertainty warnings appear in single and batch results and CSV exports. Warnings leave scores and decisions unchanged. Check a second view when prompted.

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

Use port 8501 in a trusted environment. Place an authorized export at `artifacts/bundle.pt` or set `INSPECTIQ_BUNDLE` to its path. The app verifies the release SHA-256 before loading. For a different trusted export, set `BUNDLE_SHA256` to its independently verified digest. Upload JPEG or PNG files, at most 10 MB and 16 megapixels each. Single downloads a CSV and, when available, a heatmap in a ZIP. Batch exports per-file outcomes. Photos stay in session memory. Do not expose this development server to untrusted traffic.

## Verify an existing private run

With the training dependencies installed, put the extracted Colab output in `private/colab/run` and use the independently audited `private/manifest.json` as reference. This command checks all three MLflow runs, the winner, the bundle and the saved predictions without fitting any models.

```bash
python -m scripts.verify_run private/colab/run
```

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

**Community Cloud** · Choose [this repository](https://github.com/umang-kumar03/InspectIQ), branch `main`, entry point `app.py`, Python 3.12. Use a private app with authorized viewers. For permitted private research hosting, use a private Hugging Face model repository. Set the top-level Streamlit secrets `BUNDLE_URL` (https://huggingface.co/OWNER/REPO/resolve/main/bundle.pt), `BUNDLE_SHA256` (verified lowercase SHA-256) and `BUNDLE_HF_TOKEN` (fine-grained read access to that repository alone). Keep write and dataset tokens out of Streamlit. The stable URL allows fresh downloads after restarts while access remains valid. For other HTTPS signed URLs omit the token and renew the URL before expiry. Compute it locally with `sha256sum artifacts/bundle.pt`. Never put links or credentials in Git. The app verifies up to 32 MiB in memory. No dataset or training job is needed at startup.

## Repository map

| Path | Role |
|---|---|
| app.py, .streamlit | Single and batch interface |
| src/inspectiq/inference.py | CNN, preprocessing, Grad-CAM, validation and exports |
| src/inspectiq/data.py | Pinned acquisition, auditing and grouped selection |
| src/inspectiq/train.py | Training, MLflow, model selection and evaluation |
| configs, scripts, notebooks | Defaults, command-line pipeline and Colab |
| tests, reports, docs | Offline checks, evidence and interpretation |

### HTTPS reverse proxies

A successful health check alone can hide a failed Streamlit WebSocket. Forward the original Host and Origin, keep the WebSocket upgrade headers on `/_stcore/stream`, and route uploads and other paths to the same instance. If the proxy rewrites Host, explicitly configure the public hostname so Streamlit can validate the origin without trying to discover its external IP. The following Compose profile assumes an authenticated HTTPS proxy on port 443. Restrict backend port access to that proxy. The model directory must contain only the private bundle and allow read access for container UID 10001.

```bash
export INSPECTIQ_HOST=your-private-app.example.org
export INSPECTIQ_WEIGHTS="$PWD/artifacts"
docker compose -f compose.preview.yaml up -d --build
```

Replace the example hostname with the exact hostname shown by your proxy. Use no scheme, path or port. Keep CORS and XSRF protection enabled. Verify a 101 response on the WebSocket and a completed inspection after sign-in. This profile is for Docker only. Streamlit Community Cloud manages its own proxy and hostname.
