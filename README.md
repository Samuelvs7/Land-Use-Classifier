<div align="center">

# AeroClassify

**AI-powered land-use intelligence from aerial imagery.**

Classify high-resolution aerial photographs into 21 land-use categories with fine-tuned
ResNet-50, EfficientNet-B0 and ViT-B/16 models, and see *why* with Grad-CAM.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![Best test accuracy](https://img.shields.io/badge/Best%20test%20accuracy-99.37%25-3fd0a6)


**Live demo:** https://huggingface.co/spaces/samuelvs7/aeroclassify

</div>

---

## Contents

1. [Overview](#overview)
2. [Features](#features)
3. [Screenshots](#screenshots)
4. [System architecture](#system-architecture)
5. [Technologies](#technologies)
6. [Dataset](#dataset)
7. [Models and training](#models-and-training)
8. [Model performance](#model-performance)
9. [Installation](#installation)
10. [Running the application](#running-the-application)
11. [API reference](#api-reference)
12. [Testing](#testing)
13. [Deployment](#deployment)
14. [Project structure](#project-structure)
15. [Troubleshooting](#troubleshooting)

---

## Overview

AeroClassify is an end-to-end deep-learning project for scene-level land-use classification of aerial
orthophotos (UC Merced Land Use dataset). It contains:

- **Research notebooks** for data exploration, transfer-learning of three architectures, and evaluation on a held-out test split.
- **A Flask REST API** that loads the trained checkpoints once and serves predictions with Grad-CAM explanations.
- **A React web application** with an overview, dashboard, classification workspace, Grad-CAM explainability page and dataset explorer.

## Features

| Area | What it does |
| --- | --- |
| **Classification workspace** | Drag-and-drop or browse (JPEG, PNG, TIFF, up to 10 MB), client- and server-side validation, model selection, upload progress, top-3 predictions with confidence bars, processing time. |
| **Grad-CAM** | Live heatmaps for ResNet-50 and EfficientNet-B0 with an opacity slider and download. ViT-B/16 is clearly marked as unsupported; no fake heatmap is shown. |
| **Dashboard** | Live server and model status, dataset summary, test-set performance, and the classifications made in the current browser session (kept only in that tab). |
| **Dataset explorer** | All 21 classes with descriptions and a sample tile each; browses original images when the dataset is available on the server. |
| **Robust backend** | Safe image decoding (corrupt, truncated, oversized, disguised files), consistent JSON errors, readiness-aware health check, leak-free Grad-CAM, structured logging, Waitress production server. |

## Screenshots

> The screenshots were taken on a machine without the trained checkpoints, so the status shows
> “No models loaded”. All metrics shown come from `results/metrics`.

| Overview | Classification workspace |
| :---: | :---: |
| ![Overview](docs/screenshots/home.png) | ![Workspace](docs/screenshots/classify.png) |

| Dashboard | Explainability |
| :---: | :---: |
| ![Dashboard](docs/screenshots/dashboard.png) | ![Explainability](docs/screenshots/explainability.png) |

| Dataset explorer |
| :---: |
| ![Dataset](docs/screenshots/dataset.png) |

## System architecture

```text
 Browser (React SPA)                       Flask API (backend/)                          Files
┌────────────────────────┐   /api/*    ┌──────────────────────────────────┐
│ Overview · Dashboard   │ ──────────▶ │ app.py        routes, validation,│◀── results/metrics/*.json
│ Classify               │             │               JSON errors        │◀── results/plots, results/gradcam
│ Explainability         │ ◀────────── │ images.py     safe image decode  │
│ Dataset                │    JSON     │ inference.py  ModelManager       │◀── checkpoints/<arch>_best.pt
└────────────────────────┘             │ gradcam.py    Grad-CAM (hooks    │
        ▲                              │               released per call) │◀── ../UCMerced_LandUse (optional)
        │  static files (frontend/dist)└──────────────────────────────────┘
        └───────────── served by the same Flask / Waitress process ──────────────
```

- **Development:** Vite (`:5173`) serves the React app with hot reload and proxies `/api` to Flask (`:5000`).
- **Production:** `npm run build` writes `frontend/dist`; Flask (behind Waitress) serves the SPA and the API from one origin, so no CORS is needed.
- Models are loaded **once** at startup. Each model has a lock, so a prediction and its Grad-CAM pass never interleave with another request on the same model. For CNNs the prediction and Grad-CAM share a single forward pass.

## Technologies

| Layer | Stack |
| --- | --- |
| Deep learning | PyTorch, torchvision (ResNet-50, EfficientNet-B0, ViT-B/16), mixed-precision training |
| Data & evaluation | scikit-learn, pandas, matplotlib, seaborn, Jupyter |
| Backend | Flask 3, Waitress, Pillow, NumPy |
| Frontend | React 19, Vite 6, hand-built SVG charts, lucide-react icons |
| Tests | pytest (Flask test client) |

## Dataset

**UC Merced Land Use** — Yang & Newsam, *Bag-of-Visual-Words and Spatial Extensions for Land-Use Classification*, ACM SIGSPATIAL 2010.

- 2,100 RGB images, 256×256 pixels, ≈0.3 m (1 ft) per pixel, from the USGS National Map Urban Area Imagery.
- 21 classes × 100 images: agricultural, airplane, baseball diamond, beach, buildings, chaparral, dense residential, forest, freeway, golf course, harbor, intersection, medium residential, mobile home park, overpass, parking lot, river, runway, sparse residential, storage tanks, tennis court.
- Stratified split with seed 42: **1,470 train / 315 validation / 315 test** (file lists in `results/split_metadata.json`).

The dataset is not stored in this repository. Download it from the
[UC Merced website](http://weegee.vision.ucmerced.edu/datasets/landuse.html) and place it **next to** the project folder:

```text
Projects/
├── Land-Use-Classifier/        ← this repository
└── UCMerced_LandUse/
    └── Images/
        ├── agricultural/agricultural00.tif …
        └── …
```

The web app's sample tiles (`frontend/public/samples/`) were cropped from `results/plots/sample_images.png`, the
one-per-class figure exported by the exploration notebook. They are dataset images, so predictions on them are a demo,
not a measure of generalisation.

## Models and training

All three models start from torchvision ImageNet-1K weights and are fine-tuned end-to-end with a 21-way classification head.

| | ResNet-50 | EfficientNet-B0 | ViT-B/16 |
| --- | --- | --- | --- |
| Head | `fc` → Linear(2048, 21) | `classifier[1]` → Linear(1280, 21) | `heads.head` → Linear(768, 21) |
| Learning rate | 1e-4 | 1e-4 | 3e-5 |
| Grad-CAM layer | `layer4[-1]` | `features[-1]` | not applicable |

**Shared protocol** (`notebooks/02_train_models.ipynb`):

- Input 224×224, ImageNet normalisation.
- Training augmentation: random horizontal and vertical flips, a random rotation of 0°/90°/180°/270°, colour jitter (brightness 0.2, contrast 0.2, saturation 0.1). No augmentation for validation/test.
- AdamW (weight decay 0.01), 1 epoch linear warm-up then cosine annealing, max 15 epochs, batch size 16.
- Cross-entropy with label smoothing 0.1, mixed precision (`torch.amp`), early stopping with patience 4 on validation accuracy; the best epoch is saved to `checkpoints/<arch>_best.pt`.

## Model performance

Held-out **test set** (315 images, 15 per class), from `results/metrics/metrics.json`:

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Parameters | Latency* |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-50 | 98.10% | 0.9831 | 0.9810 | 0.9807 | 23.6 M | 8.9 ms |
| EfficientNet-B0 | 96.51% | 0.9677 | 0.9651 | 0.9651 | 4.0 M | 13.5 ms |
| **ViT-B/16** | **99.37%** | **0.9940** | **0.9937** | **0.9936** | 85.8 M | 12.7 ms |

\* Mean of 100 single-image forward passes on the evaluation machine's GPU.

Best validation accuracy stored in the checkpoints: ResNet-50 99.68%, EfficientNet-B0 98.73%, ViT-B/16 100%.
Validation accuracy was used to select the best epoch and is therefore optimistic; the test split is the fair comparison.

## Installation

### Prerequisites

- Python 3.10+ (verified with 3.11)
- Node.js 18+ and npm (only to build or develop the frontend)
- Optional: an NVIDIA GPU with CUDA. Inference also runs on CPU.

### 1. Python environment

```powershell
cd Land-Use-Classifier
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate

# PyTorch first — pick ONE:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # NVIDIA GPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu     # CPU only

pip install -r requirements.txt        # web app only
pip install -r requirements-dev.txt    # + notebooks and tests
```

### 2. Model checkpoints

The trained weights are not in git (≈430 MB). Put them in `checkpoints/`:

```text
checkpoints/
├── resnet50_best.pt          (~90 MB)
├── efficientnet_b0_best.pt   (~16 MB)
└── vit_b_16_best.pt          (~327 MB)
```

They are produced by `notebooks/02_train_models.ipynb`. The server starts without them, but reports
`"status": "unavailable"` and refuses predictions until at least one is present.

### 3. Frontend

```powershell
cd frontend
npm install
npm run build        # writes frontend/dist, which Flask serves
cd ..
```

## Running the application

### Production-like (one process, one port)

```powershell
python -m backend.serve
```

Open **http://127.0.0.1:5000**. The log shows which checkpoints were loaded:

```text
INFO    backend.inference: Loaded resnet50 (val_acc=0.9968...) on cuda
INFO    backend.inference: Loaded efficientnet_b0 (val_acc=0.9873...) on cuda
INFO    backend.inference: Loaded vit_b_16 (val_acc=1.0) on cuda
INFO    aeroclassify: Serving on http://127.0.0.1:5000 with 4 threads
```

### Development (hot reload)

```powershell
python -m backend.app          # terminal 1 — Flask dev server on :5000
cd frontend; npm run dev       # terminal 2 — Vite on :5173, proxies /api to :5000
```

Open **http://localhost:5173**.

### Configuration

All settings are optional environment variables (see `backend/config.py`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `AEROCLASSIFY_CHECKPOINT_DIR` | `checkpoints/` | Folder with `<arch>_best.pt` files |
| `AEROCLASSIFY_MODELS` | all three | Comma-separated subset to load, e.g. `resnet50,efficientnet_b0` |
| `AEROCLASSIFY_RESULTS_DIR` | `results/` | Metrics, plots and Grad-CAM figures |
| `AEROCLASSIFY_DATASET_ROOT` | `../UCMerced_LandUse` | Enables browsing original images |
| `AEROCLASSIFY_FRONTEND_DIST` | `frontend/dist` | Built web app |
| `AEROCLASSIFY_MAX_UPLOAD_MB` | `10` | Upload size limit |
| `AEROCLASSIFY_HOST` / `AEROCLASSIFY_PORT` | `127.0.0.1` / `5000` | Bind address |
| `AEROCLASSIFY_THREADS` | `4` | Waitress worker threads |
| `AEROCLASSIFY_CORS_ORIGINS` | *(off)* | Comma-separated origins, only if the frontend is hosted elsewhere |
| `AEROCLASSIFY_LOG_LEVEL` | `INFO` | Logging level |
| `VITE_API_BASE` *(build time)* | same origin | API URL when the frontend is hosted separately |

## API reference

Every response is JSON with a `success` flag. Errors have the form `{"success": false, "error": "message"}`;
internal details and tracebacks are only written to the server log.

### `GET /api/health`

Liveness and readiness. HTTP **200** when at least one model is loaded, **503** when none is.

```json
{ "success": true, "status": "ready", "app": "running",
  "models_loaded": 3, "models_expected": 3, "default_model": "vit_b_16", "device": "cuda" }
```

`status` is `ready` (all requested models loaded), `degraded` (some) or `unavailable` (none).

### `GET /api/models`

All supported models, loaded or not, plus the class list and upload limits.

```json
{ "success": true, "default": "vit_b_16", "num_classes": 21, "classes": ["agricultural", "..."],
  "upload": { "max_mb": 10, "extensions": ["jpg", "jpeg", "png", "tif", "tiff"] },
  "models": [ { "name": "resnet50", "display_name": "ResNet-50", "family": "CNN",
                "available": true, "status": "loaded", "val_accuracy": 0.9968,
                "parameters": 23551061, "supports_gradcam": true, "gradcam_layer": "layer4[-1]",
                "is_default": false, "...": "..." } ] }
```

### `POST /api/predict`

`multipart/form-data` fields:

| Field | Required | Description |
| --- | --- | --- |
| `file` | yes | JPEG, PNG or TIFF image, at most 10 MB, at least 32×32 px |
| `model` | no | `resnet50`, `efficientnet_b0` or `vit_b_16` (default: best validation accuracy) |
| `gradcam` | no | `true` (default) or `false` |

```powershell
curl.exe -F "file=@tile.tif" -F "model=resnet50" http://127.0.0.1:5000/api/predict
```

Response shape (values shown are illustrative):

```json
{ "success": true, "predicted_class": "harbor", "confidence": 99.12,
  "top3": [ { "class": "harbor", "confidence": 99.12 }, "..." ],
  "model_used": "resnet50", "model_display_name": "ResNet-50", "supports_gradcam": true,
  "processing_ms": 41.3, "device": "cuda", "image_size": [256, 256],
  "gradcam": "<base64 PNG overlay>", "heatmap": "<base64 PNG heatmap>", "gradcam_available": true }
```

| Status | When |
| --- | --- |
| 400 | Missing/empty file, unsupported extension or real format, corrupt or truncated image, image too small/large, unknown or unloaded model |
| 413 | Upload larger than the limit |
| 503 | No models loaded |
| 500 | Unexpected inference failure (details in the server log only) |

### Other endpoints

| Endpoint | Description |
| --- | --- |
| `GET /api/metrics` | `results/metrics/metrics.json`, training histories, split sizes and the list of saved figures |
| `GET /api/results/<plots\|gradcam>/<file>.png` | A saved figure (only these two folders, only `.png`) |
| `GET /api/dataset` | Whether the dataset is present and image counts per class |
| `GET /api/dataset/<class>/<index>` | PNG thumbnail of an original dataset image |

## Testing

```powershell
python -m pytest tests -v
```

- `tests/test_api.py` (39 tests) runs **without** the real checkpoints. It writes checkpoints with *random*
  weights to a temporary folder to exercise the full pipeline: health/readiness states, model listing, prediction
  for each model, Grad-CAM availability, hook release, every validation error, upload limits, path-traversal
  protection, the metrics and dataset endpoints, and SPA routing. Prediction *values* from these random models are never asserted.
- `tests/test_real_models.py` loads the real checkpoints and checks they classify the 21 sample tiles correctly.
  It is skipped automatically when `checkpoints/` is missing.

Frontend build check:

```powershell
cd frontend; npm run build
```

## Deployment

### Hugging Face Space (live)

The app runs at **https://huggingface.co/spaces/samuelvs7/aeroclassify** (direct: https://samuelvs7-aeroclassify.hf.space).
It uses a free ZeroGPU Space: `deploy/huggingface/app.py` serves the same Flask API and React build through
`gr.Server`, and the models run on CPU, so no GPU quota is used. To redeploy after changes:

```powershell
cd frontend; npm run build; cd ..
python deploy/huggingface/stage.py E:eroclassify-space
hf upload samuelvs7/aeroclassify E:eroclassify-space . --repo-type space
```

### Docker

The repository includes a `Dockerfile` (multi-stage: builds the frontend, then a slim Python image with CPU PyTorch
and Waitress). Checkpoints are mounted at runtime rather than baked into the image:

```bash
docker build -t aeroclassify .
docker run -p 5000:5000 -v "$(pwd)/checkpoints:/app/checkpoints:ro" aeroclassify
```

**Resource planning**

- Loading all three models takes roughly **1.5–2 GB RAM** on CPU (ViT-B/16 alone is ~330 MB of weights plus PyTorch overhead). Typical free tiers (512 MB) **cannot** run the full application.
- On small instances load only the CNNs: `AEROCLASSIFY_MODELS=resnet50,efficientnet_b0` (~110 MB of weights).
- Use a single process with threads (Waitress) so the weights are loaded once; multiple worker *processes* would each load their own copy.
- CPU inference takes a fraction of a second per image for the CNNs and longer for ViT; Grad-CAM adds one backward pass.
- Put a reverse proxy (nginx, Caddy, a cloud load balancer) in front for TLS. Point its health check at `/api/health` (HTTP 503 = not ready).

## Project structure

```text
Land-Use-Classifier/
├── backend/
│   ├── app.py            # Flask app factory, routes, error handling
│   ├── config.py         # Environment-based configuration
│   ├── images.py         # Safe upload decoding and validation
│   ├── inference.py      # ModelManager: loads checkpoints once, predicts
│   ├── gradcam.py        # Grad-CAM with hooks released after every call
│   └── serve.py          # Production entry point (Waitress)
├── frontend/
│   ├── public/           # favicon, samples/ (21 class tiles)
│   ├── src/
│   │   ├── pages/        # Home, Dashboard, Classify, Explainability, Dataset
│   │   ├── components/   # Layout, charts, UI primitives
│   │   ├── context/      # Backend data provider (health, models, metrics, session history)
│   │   ├── data/         # Class descriptions
│   │   ├── lib/          # Router, formatting helpers
│   │   ├── api.js        # API client
│   │   └── styles.css
│   └── vite.config.js
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_train_models.ipynb
│   └── 03_evaluation.ipynb
├── results/
│   ├── metrics/          # metrics.json, model_comparison.csv, training_histories.json
│   ├── plots/            # confusion matrices, curves, comparisons
│   ├── gradcam/          # Grad-CAM figures on test images
│   └── split_metadata.json
├── checkpoints/          # put the trained .pt files here (see README inside)
├── tests/                # pytest suite
├── docs/screenshots/
├── utils.py              # Classes, transforms, dataset loading and splitting (shared)
├── requirements.txt      # Runtime dependencies
├── requirements-dev.txt  # + notebooks and tests
├── Dockerfile
└── README.md
```

`checkpoints/`, `frontend/dist/`, `frontend/node_modules/` and the dataset are generated or downloaded locally and are git-ignored.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| Status shows **“No models loaded”** / `/api/health` returns 503 | Put the three `*_best.pt` files in `checkpoints/` (or set `AEROCLASSIFY_CHECKPOINT_DIR`) and restart. |
| `http://127.0.0.1:5000` shows *“The web interface has not been built yet”* | Run `cd frontend && npm install && npm run build`, or use the dev server on :5173. |
| Dev server says **“Cannot reach the AeroClassify server”** | Start Flask (`python -m backend.app`) on port 5000. To use another address set `AEROCLASSIFY_BACKEND=http://host:port` before `npm run dev`. |
| `localhost:5000` does not load but `127.0.0.1:5000` does | Your system resolves `localhost` to IPv6. Use `127.0.0.1`, or set `AEROCLASSIFY_HOST=::` (IPv6 only). |
| `ImportError: numpy.core.multiarray failed to import` in **cv2** | An old OpenCV build is installed next to NumPy 2. The backend no longer needs OpenCV; uninstall it or `pip install -U opencv-python-headless`. |
| TIFF preview is blank in the browser | Most browsers cannot display TIFF. The file is still classified on the server; the Grad-CAM overlay is shown instead. |
| Out of memory when starting | Load fewer models: `AEROCLASSIFY_MODELS=resnet50,efficientnet_b0`. |
| Notebook paths fail | Run the notebooks from `notebooks/` with the dataset at `../UCMerced_LandUse` (relative to the project folder). |

---

**Credits** — Dataset: UC Merced Land Use (Yang & Newsam, 2010). Grad-CAM: Selvaraju et al., ICCV 2017.
Course project, Deep Learning — Semester VII.
