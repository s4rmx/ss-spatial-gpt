# spatial-gpt

Consolidated workspace for two complementary construction-site AI pipelines built for Maaksons. Both pipelines live here and share the same Stella SLAM engine.

---

## What's inside

| Directory | Pipeline | Interface | Purpose |
|-----------|----------|-----------|---------|
| [`vpa-pipeline/`](vpa-pipeline/README.md) | VPA Scan-Comparison | Shell scripts + Docker | Compare two 360° site walks; produce before/after change analysis |
| [`vpa-pipeline/ChangeAnalysis-Report/`](vpa-pipeline/ChangeAnalysis-Report/) | VPA Report Builder | Python script | Convert vpa-pipeline AI output → branded client PDF |
| [`spatial-app/`](spatial-app/README.md) | Spatial GPT | Web app (FastAPI + React) | Chat-first single-walk instance tracking, workplan assessment |
| [`spatial-app/ChangeAnalysis-Report/`](spatial-app/ChangeAnalysis-Report/) | Spatial App Report Builder | Python scripts | Convert spatial-app run output → branded client PDFs (single-walk or scan-to-scan) |

---

## Pipeline comparison

|  | **vpa-pipeline** | **spatial-app** |
|--|-----------------|----------------|
| **Purpose** | Offline scan-to-scan construction progress analysis | Interactive single-walk object tracking and site intelligence |
| **Input** | Two 360° walk videos (`scan1.mp4`, `scan2.mp4`) | One 360° walk video or frame folder |
| **Interface** | Shell scripts, Docker Compose | Web UI (browser), FastAPI, or CLI (`run_pipeline.py`) |
| **Key stages** | Stella SLAM → DINOv2 matching → Gemini VQA | SigLIP retrieval → Gemini detection → EDM tracking → Stella scene understanding |
| **Primary output** | Aligned before/after frame pairs, SSIM stats, Gemini change report (MD/HTML/PDF) | Object counts, evidence crops, site condition report, workplan gap analysis |
| **Client PDF** | `ChangeAnalysis-Report/generate_client_pdf.py` → Site Visual Progress Report | `ChangeAnalysis-Report/generate_site_report.py` → Site Condition Report |
| **When to use** | "What changed between walk A and walk B?" | "What is on site right now? How many cranes?" |
| **Stella SLAM** | Zone A — always runs (maps both scans) | Phase 3 — optional (scene understanding + station sampling) |
| **GPU required** | Yes (Zone A SLAM + Zone B matching) | Recommended (SigLIP + EDM); CPU fallback for some stages |

---

## Quick start

### Prerequisites

- Docker + NVIDIA Container Toolkit (for SLAM and matching stages)
- Python 3.10+ with pip
- Node.js 18+ (for the web UI)
- A `GEMINI_API_KEY` from Google AI Studio

### 1. Configure environment

```bash
# vpa-pipeline
cp vpa-pipeline/.env.example vpa-pipeline/.env
# spatial-app
cp spatial-app/.env.example spatial-app/.env
# Fill in GEMINI_API_KEY in each .env (and HF_TOKEN if using SAM2)
```

See [`.env.example`](.env.example) for the full knob reference across both pipelines.

### 2. Build Docker images (once)

Both pipelines share the same Stella SLAM image and stella-tools image.

```bash
cd vpa-pipeline
./scripts/build_images.sh
```

This builds four images: `stella_vslam-iridescence`, `vpa-pipeline-stella-tools`, `vpa-pipeline-matching`, `vpa-pipeline-site-report`.

### 3. Install Python dependencies

```bash
# spatial-app
pip install -r spatial-app/requirements.txt
```

vpa-pipeline Python packages are installed inside Docker images; no host install needed.

### 4. Start the Spatial GPT web app

```bash
# Install frontend dependencies (first time only)
cd spatial-app/frontend && npm install && cd ../..

# Start backend + frontend together
./scripts/start_spatial_app.sh

# Or separately:
./scripts/start_spatial_app.sh --api   # FastAPI on :8000
./scripts/start_spatial_app.sh --ui    # Vite on :5173
```

Open **http://localhost:5173** in your browser.

### 5. Run a vpa-pipeline scan comparison

```bash
cd vpa-pipeline

# Seed input videos (or drop scan1.mp4 + scan2.mp4 manually into data/incoming/<run_id>/)
./scripts/seed_incoming.sh <run_id>

# Run full pipeline (SLAM → matching → Gemini report)
./scripts/run_e2e.sh <run_id>

# Interactive chat agent for the run
./scripts/chat.sh <run_id>
```

### 6. Generate client-facing PDFs

**After a vpa-pipeline run** (scan-to-scan progress report):
```bash
cd vpa-pipeline/ChangeAnalysis-Report
python generate_client_pdf.py --ai-dir ../data/runs/<run_id>/ai
```

**After a spatial-app run with scene understanding** (single-walk site condition):
```bash
cd spatial-app/ChangeAnalysis-Report
python generate_site_report.py --run-dir ../outputs/<run_dir>
```

---

## Sequential execution order

For a full end-to-end workflow covering both pipelines:

```
1. [vpa-pipeline] Build Docker images          ./vpa-pipeline/scripts/build_images.sh
2. [vpa-pipeline] Seed / prepare run           ./vpa-pipeline/scripts/seed_incoming.sh <run_id>
3. [vpa-pipeline] Run scan comparison          ./vpa-pipeline/scripts/run_e2e.sh <run_id>
4. [vpa-pipeline] Client PDF (optional)        python vpa-pipeline/ChangeAnalysis-Report/generate_client_pdf.py
5. [vpa-pipeline] Interactive chat (optional)  ./vpa-pipeline/scripts/chat.sh <run_id>

6. [spatial-app]  Start web app                ./scripts/start_spatial_app.sh
7. [spatial-app]  New Run → extract frames     Browser: Dashboard → New Run
8. [spatial-app]  Chat queries / counts        Browser: Run → Chat tab
9. [spatial-app]  Workplan assessment          Browser: Workplan tab → Upload CSV
10.[spatial-app]  Client PDF (optional)        python spatial-app/ChangeAnalysis-Report/generate_site_report.py
```

Steps 1–5 and 6–10 are independent; run either or both depending on the task.

---

## Directory map

```
spatial-gpt/
├── README.md                       ← you are here
├── PIPELINES.md                    ← deep-dive: execution order, CLI flags, API reference
├── .env.example                    ← combined knob reference for both pipelines
├── scripts/
│   └── start_spatial_app.sh        ← starts FastAPI + Vite frontend
│
├── vpa-pipeline/                   ← Scan-comparison pipeline (Zone A/B/C)
│   ├── README.md                   ← vpa-pipeline quick start
│   ├── RUNNING.md                  ← detailed runbook + troubleshooting
│   ├── docs/TECHNICAL_METHOD.md    ← formal geometry writeup
│   ├── scripts/                    ← run_e2e.sh, chat.sh, seed_incoming.sh, ...
│   ├── packages/                   ← vpa_common, matching (DINOv2), vpa_ai (Gemini)
│   ├── vslam/                      ← Stella VSLAM C++ + kodifly Python export scripts
│   ├── data/
│   │   ├── incoming/               ← input videos + meta.json per run
│   │   └── runs/ → (symlink)       ← output runs (symlinked to original location)
│   ├── docker-compose.yml
│   └── ChangeAnalysis-Report/      ← client PDF builder for scan-to-scan reports
│       ├── generate_client_pdf.py
│       └── report_metadata.json
│
└── spatial-app/                    ← Spatial GPT web app (chat + tracking)
    ├── README.md                   ← spatial-app quick start
    ├── CODEBASE.md                 ← full engineer reference
    ├── backend/                    ← FastAPI routes (runs, chat, workplan, compare)
    ├── frontend/                   ← React + Vite UI
    ├── pipeline/                   ← SigLIP, Gemini detector, EDM tracker
    ├── scene_understanding/        ← Stella runner, station sampling, VQA synthesis
    ├── agent/                      ← Gemini function-calling chat agent
    ├── report/                     ← HTML + PDF report generators
    ├── workplan/                   ← CSV schedule store, AI expand, gap assessment
    ├── compare/                    ← Cross-scan Gemini diff
    ├── run_pipeline.py             ← CLI batch entry point
    ├── outputs/ → (symlink)        ← run outputs (symlinked to original location)
    └── ChangeAnalysis-Report/      ← client PDF builders for spatial-app runs
        ├── generate_site_report.py ← single-walk Site Condition Report
        └── generate_client_pdf.py  ← scan-to-scan Site Visual Progress Report
```

---

## How the two pipelines connect

```
vpa-pipeline/vslam/  ←──── used by ────── spatial-app/scene_understanding/stella_runner.py
                                           (STELLA_PIPELINE_DIR in spatial-app/.env)

vpa-pipeline/data/runs/<id>/ai/  ←── read by ── spatial-app/ChangeAnalysis-Report/generate_client_pdf.py
                                                 vpa-pipeline/ChangeAnalysis-Report/generate_client_pdf.py
```

All cross-pipeline references resolve relative to this repo root; no absolute machine paths are used.

---

## Detailed documentation

- **[PIPELINES.md](PIPELINES.md)** — per-pipeline CLI reference, all flags, output layouts, configuration knobs
- **[vpa-pipeline/README.md](vpa-pipeline/README.md)** — vpa-pipeline from-scratch + demo quick start
- **[vpa-pipeline/RUNNING.md](vpa-pipeline/RUNNING.md)** — detailed vpa-pipeline runbook
- **[vpa-pipeline/docs/TECHNICAL_METHOD.md](vpa-pipeline/docs/TECHNICAL_METHOD.md)** — formal geometry writeup
- **[spatial-app/README.md](spatial-app/README.md)** — spatial-app quick start and architecture sketch
- **[spatial-app/CODEBASE.md](spatial-app/CODEBASE.md)** — full spatial-app engineer reference
