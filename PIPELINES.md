# PIPELINES — Technical Reference

Detailed documentation for both pipelines in this repository. For a quick-start overview see [README.md](README.md).

---

## Table of contents

1. [vpa-pipeline — Scan-Comparison Pipeline](#vpa-pipeline)
   - [Overview](#vpa-overview)
   - [Zones and execution order](#vpa-zones)
   - [Entry points and CLI flags](#vpa-entry-points)
   - [Input format](#vpa-input)
   - [Output layout](#vpa-output)
   - [Resume and skip flags](#vpa-resume)
   - [ChangeAnalysis-Report (client PDF)](#vpa-report-builder)
   - [Configuration knobs](#vpa-config)
2. [spatial-app — Spatial GPT Web Application](#spatial-app)
   - [Overview](#spa-overview)
   - [Phases and execution order](#spa-phases)
   - [Web UI walkthrough](#spa-ui)
   - [CLI batch mode](#spa-cli)
   - [API routes](#spa-api)
   - [Agent tools](#spa-tools)
   - [Output layout](#spa-output)
   - [ChangeAnalysis-Report (client PDFs)](#spa-report-builder)
   - [Configuration knobs](#spa-config)
3. [How the pipelines connect](#connection)
4. [Docker images reference](#docker)

---

<a name="vpa-pipeline"></a>
## 1. vpa-pipeline — Scan-Comparison Pipeline

<a name="vpa-overview"></a>
### Overview

`vpa-pipeline` compares two temporally separated 360° equirectangular walks of the same construction site and produces a structured before/after change analysis. It is fully Docker-based and requires no manual installation of SLAM or vision libraries on the host machine.

**When to use:** when you have two video walks (earlier + later) and need to answer "what changed on site between these two dates?"

<a name="vpa-zones"></a>
### Zones and execution order

The pipeline runs in three sequential zones, orchestrated by `scripts/run_e2e.sh`:

```
scripts/run_e2e.sh <run_id>
│
├── [prepare]    Copy data/incoming/<run_id>/ → data/runs/<run_id>/inputs/
│
├── [Zone A]     Stella SLAM (Docker: stella_vslam-iridescence)
│   │            workers/stella/run_stella.sh
│   ├── 1. SLAM scan1 video → sparse map + keyframe poses
│   ├── 2. SLAM scan2 video → sparse map + keyframe poses
│   ├── 3. Localize scan1 images inside scan2 map
│   ├── 4. Compute Sim(3) transform from top-K localized poses
│   └── 5. Export aligned bundle → data/runs/<run_id>/stella/scan1_final/
│
├── [Zone B]     DINOv2 Matching (Docker: vpa-pipeline-matching, GPU)
│   │            packages/matching/run_matching.py
│   ├── 1. Extract DINOv2 feature vectors for all keyframes
│   ├── 2. Cosine-similarity retrieval → candidate pairs
│   ├── 3. Pose band gating (no-DTW) → confident before/after frame pairs
│   ├── 4. SSIM change statistics per pair
│   └── 5. Output: step3_aligned_pairs.json + figures/
│
└── [Zone C]     Gemini AI Report (Docker: vpa-pipeline-site-report)
    │            packages/vpa_ai/
    ├── 1. Enrich pairs with trajectory metadata + station labels
    ├── 2. Export station PLY point clouds (stella-tools image)
    ├── 3. Gemini VQA per pair → per-station findings (severity, materials, issues)
    ├── 4. Synthesise executive summary + site-change report (MD → HTML → PDF)
    └── 5. Output: data/runs/<run_id>/ai/site_change_report.{md,html,json,pdf}
```

**After `run_e2e.sh` completes:**

```
scripts/chat.sh <run_id>     # Opens interactive Gemini agent REPL for the run
```

<a name="vpa-entry-points"></a>
### Entry points and CLI flags

| Script / command | Purpose |
|-----------------|---------|
| `./scripts/build_images.sh` | Build all four Docker images (run once) |
| `./scripts/seed_incoming.sh <run_id>` | Copy scan1/scan2 videos from default input location |
| `./scripts/prepare_run.sh <run_id>` | Copy incoming → runs (called automatically by run_e2e.sh) |
| `./scripts/run_e2e.sh <run_id>` | Full pipeline orchestrator |
| `./scripts/run_e2e.sh <run_id> --from-stage matching` | Resume from Zone B onward |
| `./scripts/run_e2e.sh <run_id> --from-stage enrich` | Resume from Zone C enrich step |
| `./scripts/run_e2e.sh <run_id> --from-stage site_report` | Re-run only the Gemini report |
| `./scripts/run_e2e.sh <run_id> --skip-stella` | Skip Zone A (use existing SLAM output) |
| `./scripts/run_e2e.sh <run_id> --skip-matching` | Skip Zone B |
| `./scripts/run_e2e.sh <run_id> --skip-report` | Skip Zone C report generation |
| `FORCE_STELLA=1 ./scripts/run_e2e.sh <run_id>` | Force re-run Zone A even if output exists |
| `./scripts/chat.sh <run_id>` | Interactive Gemini agent REPL |
| `./scripts/bootstrap_demo_run.sh demo` | Create a demo run from pre-computed outputs |
| `docker compose run matching` | Run Zone B container directly |
| `docker compose run site-report` | Run Zone C container directly |
| `vpa-ai enrich` | Zone C: enrich pairs with metadata |
| `vpa-ai site-report` | Zone C: generate Gemini report |
| `vpa-ai chat` | Zone C: interactive chat |
| `vpa-ai query` | Zone C: single question against an existing run |
| `vpa-ai export-pdf` | Zone C: export existing report to PDF |
| `vpa-ai create-ticket` | Zone C: create a structured issue ticket |

<a name="vpa-input"></a>
### Input format

Each run requires a folder under `data/incoming/<run_id>/`:

```
data/incoming/<run_id>/
├── scan1.mp4      # earlier walk (equirectangular 360°)
├── scan2.mp4      # later walk
└── meta.json      # { "run_id": "<run_id>", "frame_skip": 15 }
```

Copy the template from `data/incoming/_example/`. Zone C metadata (project name, dates, labels) is controlled by `vpa-pipeline/.env`.

<a name="vpa-output"></a>
### Output layout

```
data/runs/<run_id>/
├── inputs/                         # copied from incoming/
├── stella/
│   ├── scan1/, scan2/              # individual SLAM outputs
│   ├── scan1_in_scan2/             # localization results
│   └── scan1_final/                # aligned export bundle (manifest.json + poses)
├── step1_trajectory_stats.json
├── step2_vpr_retrieval.json
├── step3_aligned_pairs.json
├── step3_aligned_pairs_enriched.json
├── step4_pair_stations.ply
├── step5_baseline_comparison.json
├── figures/                        # trajectory plots, similarity heatmaps
├── ai/
│   ├── site_change_report.md
│   ├── site_change_report.html
│   ├── site_change_report.json
│   ├── site_change_report.pdf
│   ├── pair_vqa/                   # per-pair Gemini VQA JSON
│   └── evidence/
│       └── <pair_id>/
│           ├── scan1_annotated.jpg
│           └── scan2_annotated.jpg
├── logs/process.log
└── status.json
```

<a name="vpa-resume"></a>
### Resume and skip flags

`run_e2e.sh` always checks for existing outputs before running a stage. Zone A is skipped automatically if `stella/scan1_final/manifest.json` exists. Use `FORCE_STELLA=1` to override. `--from-stage` and `--skip-*` flags give fine-grained control for reruns.

<a name="vpa-report-builder"></a>
### ChangeAnalysis-Report — client PDF builder

`vpa-pipeline/ChangeAnalysis-Report/generate_client_pdf.py` reads a completed run's `ai/` folder and produces a branded client PDF ("Site Visual Progress Report") with no pipeline jargon.

```bash
cd vpa-pipeline/ChangeAnalysis-Report

python generate_client_pdf.py \
  --ai-dir ../data/runs/<run_id>/ai \
  --out-dir . \
  --metadata report_metadata.json
```

Edit `report_metadata.json` to set project name, dates, client/logo toggles before generating.

Output: `Site_Visual_Progress_Report.pdf` in `--out-dir`.

<a name="vpa-config"></a>
### Configuration knobs (`vpa-pipeline/.env`)

| Variable | Default | Description |
|----------|---------|-------------|
| `GEMINI_API_KEY` | — | Required for Zone C |
| `GEMINI_MODEL` | `gemini-3-flash-preview` | Gemini model for VQA |
| `AGENT_MODEL` | `gemini-3-flash-preview` | Model for chat agent |
| `AGENT_MAX_ITERATIONS` | `6` | Max agent tool-call rounds |
| `TARGET_SITE_PAIRS` | `6` | Target number of matched pairs |
| `CONF_PAIR_MIN` | `0.35` | Min VPR confidence to accept a pair |
| `IMAGE_MAX_SIDE` | `1024` | Max image dimension for matching |
| `FRAME_SKIP` | `15` | Frame stride for video extraction |
| `VPR_BATCH_SIZE` | `2` | DINOv2 batch size |
| `USE_SAM2` | `true` | Add SAM2 masks to evidence images |
| `HF_TOKEN` | — | Required if `USE_SAM2=true` |
| `STELLA_DOCKER_IMAGE` | `stella_vslam-iridescence:latest` | Stella SLAM image |
| `VPA_DATA_ROOT` | `/data` | Container mount point for data/ |
| `PROJECT_NAME` | `Maaksons construction site` | Report header |
| `SCAN1_LABEL` / `SCAN2_LABEL` | — | Walk labels in report |

---

<a name="spatial-app"></a>
## 2. spatial-app — Spatial GPT Web Application

<a name="spa-overview"></a>
### Overview

`spatial-app` is a full-stack web application for interactive construction site analysis from a single 360° video walk. It combines SigLIP semantic retrieval, Gemini object detection, and EDM instance tracking behind a chat-first UI. It optionally uses vpa-pipeline's Stella SLAM for deep scene understanding.

**When to use:** when you have one video walk and need to answer "how many X are on site?", "where are the Y?", or "what is the overall site condition?"

<a name="spa-phases"></a>
### Phases and execution order

The pipeline (whether triggered via chat, UI, or CLI) runs in up to four phases:

```
Phase 0  parse_query
│        Extract object label, counting mode, and intent from natural language
│        Counting modes: instance_track | stock_unit | presence | vlm_estimate
│
Phase 1  Frame extraction + SigLIP Retrieval
│        1. Extract keyframes from video (FRAME_STRIDE_SECONDS interval)
│        2. Encode all frames with SigLIP ViT-SO400M-14-SigLIP-384
│        3. Cosine search → top-K frames (RETRIEVAL_TOP_K)
│
Phase 2  Gemini Detection
│        1. Send top DETECT_MAX_FRAMES frames to Gemini with bounding box prompt
│        2. Parse bbox responses
│        3. If USE_EDM=true and mode=instance_track:
│           a. Build temporal windows around detected frames
│           b. EDM (Efficient Detection Matching) → cross-frame instance tracking
│           c. Merge overlapping tracklets → deduplicated count
│        4. Write instances.json + annotated overlay images
│
Phase 3  Scene Understanding (optional, --no-scene to skip)
│        1. Run Stella SLAM in Docker → camera trajectory + map
│        2. Sample N station frames along trajectory (SCENE_SAMPLE_FRAMES)
│        3. Gemini VQA per station → per-station findings
│        4. Synthesise overall site narrative (Gemini)
│
Report   (optional, --no-report to skip)
         1. Crop evidence images (optional SAM2 masks)
         2. Generate HTML report
         3. Convert to PDF
```

<a name="spa-ui"></a>
### Web UI walkthrough

Start the app with `./scripts/start_spatial_app.sh` then open **http://localhost:5173**.

| Page / Tab | What it does |
|------------|-------------|
| **Dashboard** | List all runs; create a New Run (triggers frame extraction) |
| **Run → Chat** | Chat with the Gemini agent for this run (preferred entry point) |
| **Run → Detection** | View detection overlays and instance counts |
| **Run → Report** | View/download site condition HTML+PDF report |
| **Run → Progress** | View site progress charts (requires scene understanding) |
| **Run → Logs** | Full process log for debugging |
| **Workplan** | Upload a project schedule CSV; AI expands acceptance criteria; assess gap vs site report |
| **Compare** | Select two runs and generate a cross-scan Gemini change analysis |

<a name="spa-cli"></a>
### CLI batch mode

```bash
cd spatial-app

# Full pipeline (parse → detect → scene → report)
python run_pipeline.py \
  --input /path/to/video.mp4 \
  --query "How many tower cranes are on site?"

# Skip scene understanding
python run_pipeline.py --input video.mp4 --query "..." --no-scene

# Skip report generation
python run_pipeline.py --input video.mp4 --query "..." --no-report

# Use a folder of pre-extracted frames
python run_pipeline.py --input /path/to/frames/ --query "..."
```

<a name="spa-api"></a>
### API routes (FastAPI on :8000)

| Method | Route | Description |
|--------|-------|-------------|
| `GET` | `/api/runs` | List all runs |
| `POST` | `/api/runs` | Create a new run (triggers frame extraction) |
| `GET` | `/api/runs/{id}` | Run detail + status |
| `POST` | `/api/runs/{id}/chat` | Send a chat message (agent) |
| `GET` | `/api/runs/{id}/logs` | Streaming process logs |
| `GET` | `/api/runs/{id}/report` | Retrieve generated report |
| `GET` | `/api/reports/{id}` | Download PDF/HTML report |
| `GET/POST` | `/api/workplan` | Workplan store + AI expand |
| `POST` | `/api/workplan/assess` | Assess workplan against site report |
| `POST` | `/api/compare` | Cross-scan comparison (two run IDs) |
| `GET` | `/outputs/{path}` | Static file serving for run outputs |

<a name="spa-tools"></a>
### Agent tools (Gemini function-calling)

The chat agent (`agent/orchestrator.py`) can call these tools:

| Tool | What it does |
|------|-------------|
| `parse_site_query` | Extract label, intent, counting_mode from natural language |
| `retrieve_frames` | SigLIP cosine search → top-K frames for a label |
| `count_instances` | Phase 2 + EDM tracking for countable equipment |
| `count_stock_units` | Phase 2 for bulk stock items (rebar, bricks, pipes, etc.) |
| `presence_coverage` | Binary presence + rough coverage percentage |
| `estimate_quantity` | VLM estimate for loose/irregular materials |
| `locate_object` | Spatial localisation + frame evidence |
| `generate_site_report` | Full Phase 3 → HTML/PDF site condition report |
| `get_visual_evidence` | Return annotated evidence frames for latest detection |

<a name="spa-output"></a>
### Output layout

```
outputs/
├── _project/
│   ├── workplan.json               # uploaded + expanded workplan
│   ├── workplan_assessment.json    # gap analysis results
│   └── comparisons/<id>/           # cross-scan Gemini diff HTML/PDF
└── <run_id>/
    ├── frames/                     # extracted keyframes
    ├── instances.json              # detection + count results
    ├── overlays/                   # annotated frames with bboxes
    ├── latest_evidence.json        # last agent detection summary
    ├── scene/
    │   ├── stella/                 # SLAM outputs (trajectory, map)
    │   ├── stations/               # sampled station frames
    │   └── frame_analyses.json     # per-station Gemini findings
    ├── site_synthesis.json         # overall site narrative
    ├── report.html / report.pdf    # site condition report
    └── sessions/                   # chat session JSONL logs
```

<a name="spa-report-builder"></a>
### ChangeAnalysis-Report — client PDF builders

Two scripts for producing branded deliverable PDFs:

#### `generate_site_report.py` — Site Condition Report (single walk)

Reads a spatial-app run's `scene/` output and produces a "Site Condition Report" PDF.

```bash
cd spatial-app/ChangeAnalysis-Report

python generate_site_report.py \
  --run-dir ../outputs/<run_id> \
  --out-dir . \
  --metadata report_metadata.json
```

Output: `Site_Condition_Report.pdf`

#### `generate_client_pdf.py` — Site Visual Progress Report (scan-to-scan)

Reads a vpa-pipeline run's `ai/` folder. Identical output format to the one in `vpa-pipeline/ChangeAnalysis-Report/`.

```bash
cd spatial-app/ChangeAnalysis-Report

python generate_client_pdf.py \
  --ai-dir ../../vpa-pipeline/data/runs/<run_id>/ai \
  --out-dir . \
  --metadata report_metadata.json
```

Output: `Site_Visual_Progress_Report.pdf`

Edit `report_metadata.json` (project name, walk dates, logo toggles) before running either script.

<a name="spa-config"></a>
### Configuration knobs (`spatial-app/.env`)

| Variable | Default | Description |
|----------|---------|-------------|
| `GEMINI_API_KEY` | — | Required |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Detection + VQA model |
| `AGENT_MODEL` | `gemini-2.0-flash` | Chat agent model |
| `AGENT_MAX_ITERATIONS` | `3` | Max agent tool-call rounds |
| `RETRIEVAL_TOP_K` | `20` | SigLIP top-K frames |
| `SIGLIP_MODEL` | `ViT-SO400M-14-SigLIP-384` | SigLIP variant |
| `SIGLIP_DEVICE` | `cuda` | Device for SigLIP |
| `DETECT_MAX_FRAMES` | `5` | Max frames sent to Gemini for detection |
| `USE_EDM` | `false` | Enable EDM instance tracking |
| `EDM_CHECKPOINT` | `pipeline/edm/model.pt` | EDM model path |
| `FRAME_STRIDE_SECONDS` | `3` | Keyframe interval |
| `FRAME_MAX_SIDE` | `1920` | Max frame dimension |
| `SCENE_SAMPLE_FRAMES` | `8` | Station frames for scene understanding |
| `STELLA_DOCKER_IMAGE` | `stella_vslam-iridescence:latest` | Shared with vpa-pipeline |
| `STELLA_PIPELINE_DIR` | `../vpa-pipeline/vslam/kodifly/pipeline` | Path to export scripts |
| `USE_SAM2` | `false` | Add SAM2 masks to report evidence |
| `HF_TOKEN` | — | Required if `USE_SAM2=true` |
| `WORK_DIR` | `outputs` | Root output directory |
| `RETRIEVAL_SCORE_MIN` | `0.05` | Min SigLIP score (below = degraded) |

---

<a name="connection"></a>
## 3. How the pipelines connect

```
vpa-pipeline/vslam/
├── vocab/orb_vocab.fbow             ← ORB vocabulary for Stella SLAM
└── kodifly/pipeline/                ← Python export scripts (Sim3, pointcloud, coords)

Used by spatial-app via:
  scene_understanding/stella_runner.py
  → STELLA_PIPELINE_DIR env var (default: ../vpa-pipeline/vslam/kodifly/pipeline)
  → STELLA_VOCAB_DIR   env var (default: ../vpa-pipeline/vslam/vocab)

vpa-pipeline/data/runs/<id>/ai/
  site_change_report.json
  evidence/<pair_id>/scan{1,2}_annotated.jpg

Used by:
  vpa-pipeline/ChangeAnalysis-Report/generate_client_pdf.py
  spatial-app/ChangeAnalysis-Report/generate_client_pdf.py
```

**Dependency direction:** spatial-app depends on vpa-pipeline (for Stella). vpa-pipeline is self-contained.

**Shared Docker images** (built once from `vpa-pipeline/scripts/build_images.sh`):
- `stella_vslam-iridescence:latest` — used by both pipelines for SLAM
- `vpa-pipeline-stella-tools:latest` — used by vpa-pipeline (Zone A export) and spatial-app (station PLY export)

---

<a name="docker"></a>
## 4. Docker images reference

| Image | Built by | Used by | Purpose |
|-------|----------|---------|---------|
| `stella_vslam-iridescence:latest` | `vpa-pipeline/vslam/Dockerfile.iridescence` | vpa-pipeline Zone A, spatial-app Phase 3 | GPU SLAM (Stella VSLAM + ORB) |
| `vpa-pipeline-stella-tools:latest` | `vpa-pipeline/docker/Dockerfile.stella-tools` | vpa-pipeline (post-SLAM export), spatial-app (station export) | open3d / msgpack / scipy point-cloud export |
| `vpa-pipeline-matching:latest` | `vpa-pipeline/docker/Dockerfile.matching` | vpa-pipeline Zone B | GPU DINOv2 visual place recognition |
| `vpa-pipeline-site-report:latest` | `vpa-pipeline/docker/Dockerfile.site-report` | vpa-pipeline Zone C | Gemini report + SAM2 + PDF |

Build all at once:

```bash
cd vpa-pipeline
./scripts/build_images.sh
```

Rebuild a single image:

```bash
cd vpa-pipeline
docker compose build matching       # or site-report / stella-tools
```
