# Codebase Overview — spatial-gpt

This is for understanding what both pipelines do, why they exist, how each piece of code works, what files to touch when something needs changing, and how to run everything end-to-end. No prior knowledge of the codebase is assumed.

---

## Table of contents

1. [What this repository is](#1-what-this-repository-is)
2. [High-level architecture](#2-high-level-architecture)
3. [Repository layout at a glance](#3-repository-layout-at-a-glance)
4. [Part A — spatial-app: Chat-first Site Intelligence](#part-a--spatial-app)
   - [A1. What spatial-app does](#a1-what-spatial-app-does)
   - [A2. Setup and first run](#a2-setup-and-first-run)
   - [A3. Phase 0 — Query understanding](#a3-phase-0--query-understanding)
   - [A4. Phase 1 — Frame extraction and SigLIP retrieval](#a4-phase-1--frame-extraction-and-siglip-retrieval)
   - [A5. Phase 2 — Gemini detection, counting, and locate](#a5-phase-2--gemini-detection-counting-and-locate)
   - [A6. Phase 3 — Stella SLAM, station analysis, and site report](#a6-phase-3--stella-slam-station-analysis-and-site-report)
   - [A7. The chat agent](#a7-the-chat-agent)
   - [A8. Workplan and progress assessment](#a8-workplan-and-progress-assessment)
   - [A9. Scan comparison](#a9-scan-comparison)
   - [A10. Report generation](#a10-report-generation)
   - [A11. Backend API](#a11-backend-api)
   - [A12. Frontend UI](#a12-frontend-ui)
   - [A13. Run workspace on disk](#a13-run-workspace-on-disk)
   - [A14. Client PDF builders](#a14-client-pdf-builders)
   - [A15. Configuration reference](#a15-configuration-reference)
5. [Part B — vpa-pipeline: Scan-Comparison Pipeline](#part-b--vpa-pipeline)
   - [B1. What vpa-pipeline does](#b1-what-vpa-pipeline-does)
   - [B2. Setup and first run](#b2-setup-and-first-run)
   - [B3. Zone A — Stella SLAM alignment](#b3-zone-a--stella-slam-alignment)
   - [B4. Zone B — DINOv2 visual place recognition and matching](#b4-zone-b--dinov2-visual-place-recognition-and-matching)
   - [B5. Zone C — Gemini report and agent chat](#b5-zone-c--gemini-report-and-agent-chat)
   - [B6. Run inputs and outputs](#b6-run-inputs-and-outputs)
   - [B7. Client PDF builder](#b7-client-pdf-builder)
   - [B8. Configuration reference](#b8-configuration-reference)
6. [How the two pipelines connect](#6-how-the-two-pipelines-connect)
7. [Data shapes quick reference](#7-data-shapes-quick-reference)
8. [Troubleshooting](#8-troubleshooting)

---

## 1. What this repository is

This repository consolidates two AI-powered construction-site analysis tools built for Maaksons. They were developed separately and are now unified here so they can be run from a single location and share common components (most importantly: the Stella SLAM engine).

**spatial-app** answers questions about a *single* 360-degree walk video. You ask it "how many cranes are on site?" or "is scaffolding present?" or "generate a site condition report" and it returns annotated evidence and a structured report. It has a full web UI.

**vpa-pipeline** compares *two* 360-degree walk videos taken at different times. It aligns the two scans geometrically, finds confident before/after frame pairs, and produces a change analysis with Gemini VQA. It runs via shell scripts.

They are designed to complement each other: vpa-pipeline is the geometry engine for deep scan-to-scan comparison; spatial-app is the chat-first single-walk intelligence layer.

---

## 2. High-level architecture

```
                          spatial-gpt/
                               │
          ┌────────────────────┴──────────────────────┐
          │                                           │
    spatial-app/                              vpa-pipeline/
  (Chat + Tracking)                        (Scan Comparison)
          │                                           │
  React UI ←→ FastAPI                   Shell scripts + Docker Compose
          │                                           │
  ┌───────┴──────┐                        ┌───────────┴───────────┐
  │  Phase 1     │                        │  Zone A               │
  │  SigLIP      │                        │  Stella SLAM          │
  │  retrieval   │                        │  (aligns two scans)   │
  ├──────────────┤                        ├───────────────────────┤
  │  Phase 2     │                        │  Zone B               │
  │  Gemini      │                        │  DINOv2 VPR           │
  │  detection   │                        │  (matches frames)     │
  │  + EDM       │                        ├───────────────────────┤
  ├──────────────┤                        │  Zone C               │
  │  Phase 3     │──uses Stella from ────▶│  Gemini report        │
  │  Stella SLAM │  vpa-pipeline/vslam/   │  + agent chat         │
  │  (optional)  │                        └───────────────────────┘
  └──────────────┘                                   │
          │                                          │
  ChangeAnalysis-Report/              ChangeAnalysis-Report/
  generate_site_report.py             generate_client_pdf.py
  generate_client_pdf.py ◀───reads ai/ output────────┘
  (single-walk PDF)                   (scan-to-scan PDF)
```

The Stella SLAM Docker image and export scripts live in `vpa-pipeline/vslam/` and are shared by both pipelines. Both pipelines produce client-facing branded PDFs through their respective `ChangeAnalysis-Report/` folders.

---

## 3. Repository layout at a glance

```
spatial-gpt/
├── README.md                       quick start and pipeline comparison
├── PIPELINES.md                    CLI reference and config knob tables
├── CODEBASE_OVERVIEW.md            ← you are here
├── .env.example                    all config knobs for both pipelines
├── .gitignore
├── scripts/
│   └── start_spatial_app.sh        convenience launcher
│
├── spatial-app/                    web application (FastAPI + React/Vite)
│   ├── agent/                      Gemini function-calling chat agent
│   ├── backend/                    FastAPI routes
│   ├── compare/                    cross-scan change analysis
│   ├── configs/                    Stella camera YAML files
│   ├── pipeline/                   core vision stages (SigLIP, Gemini, EDM)
│   ├── report/                     HTML + PDF generation
│   ├── scene_understanding/        Phase 3: Stella + station VQA
│   ├── workplan/                   schedule store, AI expand, gap assessment
│   ├── frontend/                   React + Vite UI
│   ├── ChangeAnalysis-Report/      client PDF builders (single-walk + scan-to-scan)
│   ├── construction_site_object_vocabulary.json
│   ├── run_pipeline.py             CLI batch entry point
│   ├── requirements.txt
│   └── outputs/ → (symlink)        all run outputs
│
└── vpa-pipeline/                   scan-comparison pipeline (Docker + shell)
    ├── scripts/                    orchestrator + build + seed + chat scripts
    ├── packages/
    │   ├── common/                 shared RunPaths, status.json, ProcessLogger
    │   ├── matching/               Zone B: DINOv2 VPR + SSIM
    │   └── vpa_ai/                 Zone C: Gemini report, chat, SAM2, PDF
    ├── vslam/                      Stella VSLAM C++ + kodifly Python export scripts
    ├── docker/                     Dockerfiles for all 4 images
    ├── docker-compose.yml
    ├── workers/                    per-zone wrapper scripts
    ├── packages/                   Python packages installed inside Docker images
    ├── docs/TECHNICAL_METHOD.md    formal geometry writeup
    ├── data/
    │   ├── incoming/               input videos + meta.json per run
    │   └── runs/ → (symlink)       all pipeline outputs
    └── ChangeAnalysis-Report/      client PDF builder (scan-to-scan)
```

---

<a name="part-a--spatial-app"></a>
## Part A — spatial-app: Chat-first Site Intelligence

---

### A1. What spatial-app does

spatial-app is the primary interactive tool. A site engineer records a 360-degree equirectangular walk of a construction site. That video is fed into spatial-app, which:

1. Extracts keyframes from the video at a regular interval.
2. Encodes all frames with a vision-language model (SigLIP) to create a semantic index.
3. When you ask a question ("how many mobile cranes?"), retrieves the most relevant frames using that index.
4. Sends the relevant frames to Gemini, which detects and counts objects by drawing bounding boxes.
5. Optionally runs a deep metric tracker (EDM) across adjacent frames to deduplicate the same physical object seen from multiple angles.
6. Optionally runs Stella SLAM on the video to compute real camera poses, samples a fixed number of "stations" from the walk, and asks Gemini to analyse each one for a full site condition report.
7. Lets you assess the site condition against an uploaded project schedule (workplan).
8. Lets you compare any two runs to see what changed between them.

All of this is accessible through a chat interface, a web UI, and a CLI. The chat interface is the primary way to interact because it routes naturally to whatever pipeline stage your question requires.

---

### A2. Setup and first run

**Prerequisites:**
- Python 3.10+
- Node.js 18+
- A CUDA-capable GPU (strongly recommended for SigLIP and EDM)
- Docker + NVIDIA Container Toolkit (only needed for Phase 3 Stella scene understanding)
- A `GEMINI_API_KEY` from Google AI Studio

**Install:**
```bash
cd spatial-app
pip install -r requirements.txt
cd frontend && npm install
```

**Configure:**
```bash
cp spatial-app/.env.example spatial-app/.env
# Open spatial-app/.env and set GEMINI_API_KEY at minimum
```

**Start services:**
```bash
# Start both together (from repo root)
./scripts/start_spatial_app.sh

# Or separately in two terminals:
cd spatial-app && uvicorn backend.main:app --reload --port 8000
cd spatial-app/frontend && npm run dev
```

Open `http://localhost:5173` in your browser.

**First use — browser flow:**
1. Click **New Run** on the Dashboard.
2. Drop in a video file path or upload.
3. The backend extracts frames in the background — watch the status bar.
4. Go to the **Chat** tab for that run and ask a question.

**CLI batch mode (no browser):**
```bash
cd spatial-app
python run_pipeline.py \
  --input /path/to/video.mp4 \
  --query "How many mobile cranes are on site?" \
  --work-dir outputs

# Skip Stella scene understanding (faster, no Docker needed):
python run_pipeline.py --input video.mp4 --query "..." --no-scene

# Skip HTML/PDF report:
python run_pipeline.py --input video.mp4 --query "..." --no-report
```

---

### A3. Phase 0 — Query understanding

**File:** `spatial-app/pipeline/query_parser.py`  
**Vocab:** `spatial-app/construction_site_object_vocabulary.json`

Every analysis — whether from chat, the UI, or the CLI — begins with understanding what the user is asking. A single Gemini call cross-references the user's natural language question against a fixed vocabulary of 43 labelled construction-site objects and returns a structured parse.

**The vocabulary** (`construction_site_object_vocabulary.json`) defines 43 construction-site object types. Each entry has:

| Field | What it controls |
|-------|-----------------|
| `label` | canonical identifier, e.g. `mobile_crane`, `rebar_bundle` |
| `description` | detailed visual description passed to Gemini for detection |
| `counting_mode` | how to count this object (see below) |
| `retrieval_hard` | if `true`, SigLIP may struggle (visually ambiguous at equirect scale); agent falls back more aggressively |
| `retrieval_query` | optional better text query for SigLIP instead of the label |

**Counting modes** determine the full pipeline path taken for Phase 2:

| Mode | Used for | How it counts |
|------|---------|---------------|
| `instance_track` | cranes, trucks, columns — distinct physical objects | Detection + optional EDM temporal tracking to deduplicate |
| `stock_unit` | rebar bundles, cages, stacked materials | Detection, densest single-frame count as conservative estimate |
| `presence` | slabs, walls, rubble — presence/coverage matters more than count | Fraction of retrieved frames where object is detected |
| `vlm_estimate` | loose/irregular quantities | Single VLM call asking for a rough count in natural language |

**What `parse_query()` returns:**
```json
{
  "target_label": "mobile_crane",
  "description": "large wheeled or tracked lifting crane ...",
  "intent": "count",
  "counting_mode": "instance_track",
  "retrieval_hard": false,
  "retrieval_query": "mobile crane yellow red construction site"
}
```

`intent` drives which agent tool is called next: `count`, `locate`, `presence`, `show`, `report`, `evidence`, or `other`.

---

### A4. Phase 1 — Frame extraction and SigLIP retrieval

#### Frame extraction — `spatial-app/pipeline/frame_extractor.py`

`load_or_extract_keyframes(video_path, frames_dir, stride_seconds)` opens a video with OpenCV and writes JPEG keyframes to `outputs/run_*/frames/` at the configured `FRAME_STRIDE_SECONDS` interval (default every 3 seconds). The result is a list of `FrameInfo(name, path, index, timestamp_s)`.

**Caching:** if `frames/` already contains the expected count, extraction is skipped entirely on reruns.

#### SigLIP retrieval — `spatial-app/pipeline/siglip_retriever.py`

SigLIP (`ViT-SO400M-14-SigLIP-384`) is a vision-language model that embeds both images and text into the same semantic space. This means you can compare a text description ("yellow crane at construction site") to all your keyframe images using cosine similarity and find the frames most likely to contain that object — without ever sending images to an external API for indexing.

**How it works:**
1. On first use, each 360-degree frame is encoded at multiple yaw crops (0°, 90°, 180°, 270° rotations) to handle the equirectangular distortion. All embeddings are written to `siglip_cache/*.npy`.
2. On a retrieval query, the text query is embedded and compared to all frame embeddings. The top-K frames by cosine similarity are returned as `RetrievalHit(frame_name, score, best_yaw_deg)`.
3. The cache persists: subsequent calls for different objects on the same run are instant.

`retrieve_top_k(ctx, query_text, top_k)` is the stage-level wrapper. It writes `retrieved_frames.json` and `latest_evidence.json`, and marks status `degraded` if the top score is below `RETRIEVAL_SCORE_MIN` (default 0.05) — useful for flagging when the object is probably not in the video at all.

---

### A5. Phase 2 — Gemini detection, counting, and locate

**Main files:** `spatial-app/pipeline/stages.py`, `spatial-app/pipeline/gemini_detector.py`

This phase sends the frames retrieved by SigLIP to Gemini Vision, which draws bounding boxes around detected objects. There is a hard budget of `DETECT_MAX_FRAMES` (default 5) to control API cost — SigLIP may retrieve 20 frames but only the top 5 go to Gemini.

#### Core detection function — `_detect_on_frames()`

1. Clears prior detection artifacts (overlays and `instances.json`) so the Detection tab always shows the current query only.
2. Sends each frame to `detect_objects()` in `pipeline/gemini_detector.py` concurrently via `GEMINI_WORKERS` threads.
3. `detect_objects()` sends the image to Gemini with a bounding-box prompt. Gemini returns boxes in normalised 0–1000 coordinates. These are parsed into `DetectedInstance(category, bbox_xyxy, confidence)`.
4. Writes `raw_detections.json`, `detections.jsonl`, and annotated overlay images.
5. Publishes `latest_evidence.json` with per-frame evidence cards (overlay image URLs, detection counts, bounding box metadata).

#### Counting route: `count_instances_edm()` — for `instance_track` objects

Used for things you want to count as distinct physical objects (cranes, trucks, columns).

Flow:
1. SigLIP retrieves top frames.
2. `build_windows()` (`pipeline/window_builder.py`) groups retrieved frames into temporal windows based on `WINDOW_GAP_THRESHOLD`. Each window includes `EDM_WINDOW_EXPANSION` extra frames either side for context.
3. `_detect_on_frames()` runs on all window frames.
4. **If `USE_EDM=true`:** detected crop images are fed to `MultiWindowTracker` → `EDMMatcher` (a pretrained deep metric model from `pipeline/edm/model.pt`). EDM assigns persistent IDs to object instances across frames within a window, then cross-window merges (by IoU) deduplicate the same physical object seen in multiple windows.
5. **If `USE_EDM=false`:** simpler fallback — one instance per detection cluster.
6. Output: `instances.json` with a `totals` block and a list of instances each carrying their best detection frame, confidence, and all frames they were seen in.

The EDM files:
- `pipeline/edm/edm_matcher.py` — deep metric matching: takes crop pairs, returns match probability
- `pipeline/edm/edm_tracker.py` — `WindowTracker` and `MultiWindowTracker` managing per-frame tracking state
- `pipeline/edm/edm_transforms.py` — image preprocessing for the EDM model
- `pipeline/edm/model.pt` — pretrained model weights (committed to repo)

#### Counting route: `count_stock_units()` — for `stock_unit` objects

For staged materials (rebar bundles, brick pallets). No temporal tracking. Retrieves top frames, detects boxes, and takes the densest single-frame box count as a conservative estimate of distinct units currently on site.

#### Counting route: `presence_coverage()` — for `presence` objects

For things where you care more about "is it there and where" than a count (slabs poured, wall sections, rubble). Returns the fraction of retrieved frames where the object is detected, plus a fallback that searches `scene/frame_analyses.json` if SigLIP retrieval is degraded.

#### Locate: `locate_object()` — for spatial queries

Used for "where is the X?" and "is there a Y?" questions. Retrieves top frames, detects, and returns:
- `present: bool` and an `answer: "yes" | "no"` string
- `location_text` — a human-readable summary of where the object was observed
- `evidence[]` — per-frame evidence cards with overlay URLs and optional camera pose notes if Stella has run

#### Estimate: `estimate_quantity()` — for `vlm_estimate` objects

For loose or irregular materials where a box count doesn't make sense (e.g. rough concrete volume, debris coverage). Sends frames inline to Gemini in a single call and asks for a rough estimate + confidence note. Returns a natural language answer, not a structured number.

---

### A6. Phase 3 — Stella SLAM, station analysis, and site report

**Files:** `spatial-app/scene_understanding/`  
**Called from:** `spatial-app/pipeline/stages.py:run_site_report()`

This phase builds a georeferenced understanding of the full walk, not just the retrieved frames for a single query. It is triggered by the `generate_site_report` agent tool, the **Generate Site Report** button in the UI, or the CLI unless `--no-scene` is passed.

#### Step 1: Camera trajectory — `scene_understanding/stella_runner.py`

`run_stella(frames_dir, output_dir, video_path?, ...)` runs Stella VSLAM inside the `stella_vslam-iridescence` Docker container. It feeds the walk video (or keyframes if no video) and an equirectangular camera config YAML, and produces:

- `frame_trajectory.tum` — camera pose (position + orientation) for every frame
- `keyframe_trajectory.tum` — poses for keyframes only
- `map.msg` — the full SLAM map in msgpack format (thousands of map landmarks)

After SLAM, `_export_stella_geometry()` calls the `vpa-pipeline-stella-tools` Docker container using the Python export scripts from `vpa-pipeline/vslam/kodifly/pipeline/`. This produces:

- `pointcloud.ply` / `pointcloud.pcd` — a coloured 3D point cloud of the scene built from SLAM landmarks
- `camera_frames_spheres.ply` — a small sphere at each camera position, useful for CloudCompare visualisation
- `camera_keyframes_spheres.ply` — same but only for keyframes

**Fallback:** if Docker is unavailable, a synthetic linear trajectory is generated (evenly spaced poses) so downstream stages can still run — the site report will be less accurate but still runs.

**Camera YAML auto-selection:** the script checks the frame resolution. 1920-wide frames use `configs/equirectangular_1920.yaml`; 3840-wide use `configs/equirectangular_3840.yaml`. Override with `STELLA_CAMERA_YAML` in `.env`.

**Caching:** results are cached in `trajectory.json`. Set `STELLA_FORCE=1` in `.env` to force a re-run.

#### Step 2: Walk station sampling — `scene_understanding/trajectory_sampler.py`

`sample_trajectory(trajectory, frames_dir, n_stations)` picks `SCENE_SAMPLE_FRAMES` (default 8) evenly-spaced positions from the walk trajectory. Each `SampledStation` carries the frame name, its fractional position along the walk (0.0–1.0), and its xyz camera position in the SLAM coordinate frame.

The idea: rather than asking Gemini to look at every frame (hundreds or thousands), we pick a representative set of "stations" spread evenly through the walk so that the final report covers the whole site.

#### Step 3: Station analysis — `scene_understanding/frame_analyzer.py`

`analyse_all_stations(stations)` sends each station frame to Gemini concurrently with a detailed construction-site analysis prompt. Gemini returns structured JSON per station:

```json
{
  "station_id": "station_003",
  "objects_present": ["steel columns", "formwork"],
  "activities": ["steel erection in progress"],
  "equipment": ["HIAB crane on flatbed"],
  "materials": ["prefabricated steel sections"],
  "site_conditions": ["concrete deck partially poured"],
  "issues": [],
  "severity": 1,
  "location": "north facade, gridline C",
  "bboxes": [{ "label": "column", "bbox": [0.1, 0.2, 0.4, 0.8] }]
}
```

`severity` is 0–5. Results for all stations are written to `scene/frame_analyses.json`.

#### Step 4: Site synthesis — `scene_understanding/site_synthesizer.py`

`synthesise_site_report(station_analyses)` takes all station analysis results, strips the verbose `raw_text` fields, and sends the compact list to Gemini with a site synthesis prompt. Gemini returns a full Markdown site report narrative covering the whole walk. Output is written to `scene/site_synthesis.json`:

```json
{
  "report_text": "## Executive Summary\n...\n## Key Findings\n...",
  "n_stations": 8,
  "coverage_fraction": 0.95,
  "high_severity_count": 1
}
```

#### Step 5: Evidence crops and report generation

After synthesis, `pipeline/stages.py:run_site_report()` calls:
- `report/evidence_crops.py` to crop and annotate each station frame, optionally running SAM2 segmentation on detected bounding boxes if `USE_SAM2=true`
- `report/html_report.py` to generate a self-contained HTML site report
- `report/pdf_report.py` to export it as a PDF

The full chain (Stella → sample → analyse → synthesise → crops → HTML → PDF) runs under a single `ProcessLogger` span tree so timing and status updates flow to the frontend in real-time.

---

### A7. The chat agent

**Files:** `spatial-app/agent/`

The chat agent is a Gemini function-calling session that exposes the full pipeline through natural language. You describe what you want; Gemini decides which tool to call; the tool runs the relevant pipeline stage; the result comes back as a message.

#### System prompt — `agent/system_prompt.py`

`SITE_AGENT_SYSTEM_INSTRUCTION` is a closed-world instruction that:
- Names all 9 available tools and their routing rules
- Explicitly forbids inventing quantities, locations, or names
- Defines when to call `parse_site_query` first vs when to call locate/presence directly
- Handles ambiguous queries ("show me cranes" → `retrieve_frames`, not `count_instances`)

Example routing rules from the prompt:
- "Where is X?" / "Is there X?" → `locate_object`
- "How many cranes?" → `parse_site_query` → `count_instances`
- "How many rebar bundles?" → `parse_site_query` → `count_stock_units`
- "Show me water trucks" → `retrieve_frames`
- "Generate a site report" → `generate_site_report`

#### Tool registry — `agent/tools.py`

`TOOL_SCHEMAS` is the list of Gemini function declarations (name, description, parameters JSON schema) sent on every generation call. 

`dispatch_tool(name, args, run_dir, plog)` routes to `_dispatch_inner()` which calls the appropriate stage function and wraps the result in a `ToolResult(tool, status, message, data)`. Status is one of `ok`, `error`, `degraded`, or `refused`.

The 9 tools:

| Tool | Calls | Used when |
|------|-------|-----------|
| `parse_site_query` | `query_parser.parse_query()` | Understanding what object to look for |
| `retrieve_frames` | SigLIP top-K | "Show me X", ambiguous show queries |
| `count_instances` | Phase 2 + EDM | `instance_track` objects (cranes, trucks) |
| `count_stock_units` | Phase 2 no-EDM | `stock_unit` objects (rebar, bricks) |
| `presence_coverage` | Phase 2 presence path | `presence` objects (slabs, walls) |
| `estimate_quantity` | VLM single call | `vlm_estimate` objects (concrete volume) |
| `locate_object` | Phase 2 locate path | "Where is X?", "Is there Y?" |
| `generate_site_report` | Full Phase 3 chain | "Generate a site report" |
| `get_visual_evidence` | Latest evidence read | "Show me what you found" |

`answer_presence` is a backward-compatibility alias that silently maps to `locate_object`.

#### Orchestrator — `agent/orchestrator.py`

`SiteAgentOrchestrator.run_turn(user_message, session_id)`:

1. Appends the user message to the conversation history.
2. Calls `Gemini.generate_content()` with `TOOL_SCHEMAS` enabled.
3. If Gemini returns a function call → dispatch it → append the result to history → loop (up to `AGENT_MAX_ITERATIONS`).
4. Returns an `AgentTurnResult` with the final assistant message, which tool was used, its status, and timing data.

Special in-chat commands: `/reset` clears conversation history (keeps the run); `help` returns a plain-text summary of capabilities.

#### Session persistence — `agent/session.py`

Each chat session has a UUID. Turns are appended as JSONL lines to `outputs/run_*/ai/agent_sessions/{session_id}.jsonl`. `load_session()` reconstructs Gemini-format multi-turn history for session continuation. `list_sessions()` reads all session files and returns lightweight metadata (ID, first turn timestamp, message count).

---

### A8. Workplan and progress assessment

**Files:** `spatial-app/workplan/`, `spatial-app/backend/routes/workplan.py`  
**UI:** `spatial-app/frontend/src/pages/Workplan.tsx`

The workplan feature lets a site manager upload a project schedule and ask AI to check how the current site condition matches it.

#### Workplan model — `workplan/store.py`

A workplan is a list of milestones stored as `outputs/_project/workplan.json`. Each milestone has a name, date range, AI-generated description, check criteria (what must be visually verifiable), and expected signals (what should appear on-site if this milestone is on track).

`parse_csv(content)` reads standard project schedule CSVs. It expects columns for name, start date, end date, and duration in weeks.

#### AI expand — `workplan/expand.py`

`expand_milestones(plan, force)` sends each milestone name + date range to Gemini. Gemini generates a `description`, `check_criteria[]` (specific visual evidence checks: "steel columns should be visible"), and `expected_signals[]` (what a site walk should show if the milestone is on track). **Dates are never modified.** With `force=false`, only milestones missing descriptions are expanded; with `force=true`, all are rewritten.

#### Progress assessment — `workplan/assess.py`

`assess_against_run(plan, run_dir)` reads the run's `site_synthesis.json` (the narrative from Phase 3) and `scene/frame_analyses.json` (per-station observations), combines them with the full workplan, and sends everything to Gemini in a single text-only call. No images are involved at this stage.

Gemini returns per-milestone verdicts:
```json
{
  "id": "m_structural_steel",
  "status": "in_progress",
  "progress_pct": 60,
  "confidence": 0.8,
  "evidence": ["station_003 showed steel frame erection in the east bay"],
  "rationale": "Columns are in place; beams partially installed",
  "criteria_results": [
    { "criterion": "Steel columns visible", "verdict": "met", "note": "..." },
    { "criterion": "Beam connections complete", "verdict": "partial", "note": "..." }
  ]
}
```

Plus a top-level block: `overall_pct`, `summary`, `drivers[]` (what is ahead), `gaps[]` (what is behind).

`report_is_ready(run_dir)` checks that a site synthesis or HTML report exists before allowing an assessment — you need Phase 3 to have run first.

`persist_assessment_artifacts()` writes the assessment JSON and generates a progress HTML + PDF report. Progress is also saved project-wide to `outputs/_project/progress/{run_id}.json`.

#### Workplan UI

The Workplan page shows a Gantt-style horizontal chart (one row per milestone, bars proportional to date ranges). Clicking a bar opens a detail panel with criteria verdicts and rationale. Buttons: CSV Upload, Save, Fill with AI (expand), Rewrite All, Assess against a run.

---

### A9. Scan comparison

**Files:** `spatial-app/compare/`, `spatial-app/backend/routes/compare.py`  
**UI:** `spatial-app/frontend/src/components/CompareScansDrawer.tsx`

This feature compares two spatial-app runs (two different video walks) and produces a change analysis report. Important: **this is a text-only analysis** — no images are sent to Gemini. It reads the narrative site reports from both runs and asks Gemini to extract what changed.

#### How it works — `compare/analyze.py`

`run_compare(run_dir_a, run_dir_b)`:
1. Determines which run is earlier (by `scan_date` in `status.json`, then directory mtime).
2. Reads `site_synthesis.json → report_text` for each run (truncated to 10,000 characters each).
3. Builds condensed station analyses (objects/equipment/materials/issues/severity) for each run.
4. Sends everything to Gemini in one call and asks for a structured diff.

Gemini returns:
```json
{
  "summary": "2-4 sentence overall change narrative",
  "severity_delta": 1,
  "added": ["Mobile crane has arrived on site"],
  "removed": ["Excavation rubble cleared from south corner"],
  "increased_activity": ["Steel erection accelerating"],
  "key_changes": [
    {
      "category": "equipment",
      "title": "Mobile crane on site",
      "detail": "A TADANO mobile crane was not present in scan A ...",
      "direction": "added"
    }
  ]
}
```

#### Storage — `compare/store.py`

Comparisons are stored project-wide:
```
outputs/_project/comparisons/
├── index.json
└── {earlier_id}__vs__{later_id}/
    ├── meta.json
    ├── change_analysis.json
    ├── change_analysis.html
    └── change_analysis.pdf
```

#### Report — `compare/report.py`

`generate_change_html/pdf(analysis, out_path)` builds documents from the change analysis payload. The HTML version is served inline in the UI; the PDF is available for download.

#### UI

A violet **Compare** tile on the Dashboard opens a right half-screen drawer with two run-picker dropdowns (filtered to runs that have a ready site report), a Generate button, and a results panel showing the summary, stat chips (added count, removed count, severity delta), and expandable key-change cards.

---

### A10. Report generation

**Files:** `spatial-app/report/`

#### Site report — `html_report.py`, `pdf_report.py`

`generate_html_report(run_result, station_analyses, ...)` builds a self-contained HTML page with:
- Station evidence cards (annotated frame images + findings per station)
- Instance detection charts (bar chart of object counts by category)
- The Gemini site synthesis narrative

`generate_pdf(...)` wraps the same content into a ReportLab PDF. If `USE_SAM2=true`, SAM2 segmentation masks are embedded as overlays on the evidence images.

#### Progress report — `progress_report.py`

`generate_progress_html/pdf(assessment, out_path)` generates a workplan assessment report: overall progress bar, drivers and gaps, milestone table with per-criterion verdict badges.

#### Evidence crops — `evidence_crops.py`

`generate_station_evidence(station, run_dir)` crops the annotated station image, optionally runs SAM2 on detected boxes, and writes the result to `evidence/{station_id}/annotated.jpg`.

#### SAM2 — `sam2_helper.py`

When `USE_SAM2=true`, `segment_boxes(image, boxes)` runs SAM2 instance segmentation using the detected bounding boxes as prompts, returning per-box mask PNG overlays. Requires `HF_TOKEN` for model download (first run only).

---

### A11. Backend API

**Files:** `spatial-app/backend/`

`backend/main.py` creates the FastAPI application, registers CORS for `localhost:5173` and `localhost:3000`, mounts all four route modules, exposes `GET /api/health`, and serves `outputs/` as static files at `/outputs`.

#### `backend/routes/runs.py` — run lifecycle

| Endpoint | What it does |
|----------|-------------|
| `GET /api/runs` | Lists all runs by reading each run's `status.json`, `result.json`, `instances.json` |
| `POST /api/runs` | Creates a new run, triggers frame extraction as a background task |
| `GET /api/runs/{id}` | Run detail + status |
| `POST /api/runs/{id}/chat` | Sends a user message to `SiteAgentOrchestrator.run_turn()` |
| `GET /api/runs/{id}/status/stream` | SSE endpoint: polls `status.json` every second |
| `GET /api/runs/{id}/logs` | Tails `logs/process.jsonl` |
| `PATCH /api/runs/{id}` | Updates `scan_date` immediately |

The `start_run()` handler only triggers frame extraction; all analysis stages (detection, site report) are started separately via chat or the report endpoint. This means a run can exist with just frames, waiting for a chat query.

Chat sessions are keyed by `run_id` + `session_id`. A new `SiteAgentOrchestrator` instance is created per session (sessions persist in JSONL files on disk).

#### `backend/routes/reports.py` — site report

`POST /api/runs/{id}/report` triggers `run_site_report()` as a background task. Before starting, it checks `report_status.json` to prevent duplicate runs. Status transitions: `queued` → `running:{stage_name}` → `done`.

#### `backend/routes/workplan.py`

Handles workplan upload, save, expand (AI), rewrite-all, and `POST /api/workplan/assess`.

#### `backend/routes/compare.py`

`POST /api/compare` → `run_compare()` → generates HTML/PDF → returns change analysis JSON.

---

### A12. Frontend UI

**Files:** `spatial-app/frontend/src/`

Built with React 18, Vite 4, Tailwind CSS, Recharts (charts), Lucide React (icons), React Router v6.

The Vite dev server proxies `/api/*` and `/outputs/*` to FastAPI at `:8000`. The `allowedHosts` config includes `*.ngrok-free.dev` so that remote access through an ngrok tunnel works.

#### `App.tsx`

Top-level layout with a sidebar navigation (Dashboard, Workplan). Routes: `/` → Dashboard, `/workplan` → Workplan, `/runs/:runId` → RunDetail.

#### `Dashboard.tsx`

- Four KPI tiles: Schedule progress (%), At-risk milestones, Ready scans, Compare (action tile, violet)
- Runs table: run name, scan date picker (editable inline), status badge, Chat/Report/Progress quick-action buttons
- Polls `GET /api/runs` every 5 seconds
- `CompareScansDrawer` at the bottom receives the current `runs[]` array, no extra fetch needed

#### `RunDetail.tsx` — five tabs

**Chat tab:**
- Left sidebar with session list (new/switch/delete) — session IDs are persisted in `localStorage`
- Chat input with a progress bar shown while the agent is processing
- Messages rendered with embedded evidence thumbnail images

**Detection tab:**
- Latest evidence overlay gallery — automatically cleared on each new detection query so you always see the most recent result
- Tracked instance cards showing each instance's display name and best detection frame
- Bar chart of instance counts by category (Recharts)

**Report tab:**
- Site report iframe embed (loads `outputs/{run_id}/report/site_report.html`)
- PDF download button
- Stella coverage statistics (how many stations, coverage fraction)

**Progress tab:**
- `ProgressInsights` component (reused also in Workplan page)
- Assess button (only shown if site report exists for the run)
- Progress PDF download

**Logs tab:**
- `process.jsonl` rendered as a timeline with stage name, status, duration, and metadata

#### `Workplan.tsx`

Gantt: `useMemo`-computed `timeline` over milestones, rendered as absolutely-positioned bars in a scrollable container. ResizeObserver tracks the chart width for responsive layout. Clicking a bar opens a detail panel.

#### `ProgressInsights.tsx`

Reusable display component for a `progress_assessment.json` object. Renders: overall progress bar, drivers list, gaps list, expandable milestone rows with criteria verdict badges (`met` / `partial` / `not_met` / `not_observed`).

#### `CompareScansDrawer.tsx` + `ChangeInsights.tsx`

`CompareScansDrawer` manages drawer state, fetches past comparisons from `GET /api/compare`, provides two run-pickers filtered to runs with a site report ready. `ChangeInsights` is a pure display component: stat chips (added, removed, increased-activity counts), expandable key-change cards with category and direction badges.

---

### A13. Run workspace on disk

Every scan creates a directory under `outputs/` (symlinked to the original location). Each run is named `run_{unix_ms}` unless overridden via CLI `--run-id`.

```
outputs/
├── _project/                           project-level (above individual runs)
│   ├── workplan.json                   uploaded + expanded schedule
│   ├── progress/{run_id}.json          per-run assessment snapshots
│   ├── comparisons/
│   │   ├── index.json                  catalog of all comparisons
│   │   └── {earlier}__vs__{later}/
│   │       ├── meta.json
│   │       ├── change_analysis.json
│   │       ├── change_analysis.html
│   │       └── change_analysis.pdf
│   └── logs/audit.jsonl               project-level event log
│
└── run_{ms}/
    ├── run_meta.json                   input path, run ID
    ├── status.json                     current stage, percent, message, scan_date
    ├── frame_index.json                list of extracted frames
    ├── frames/                         JPEG keyframes
    ├── siglip_cache/                   SigLIP embeddings + yaw crops (.npy files)
    ├── retrieved_frames.json           last SigLIP query result
    ├── raw_detections.json             flat list of Gemini bounding boxes
    ├── detections.jsonl                same, one JSON object per line
    ├── instances.json                  EDM / fallback instance deduplication result
    ├── stock_count.json                stock unit count result
    ├── presence.json                   presence coverage result
    ├── locate.json                     locate_object result
    ├── latest_evidence.json            current Detection tab content (cache-busted URLs)
    ├── overlays/                       bbox-annotated frame images
    ├── overlays_instances/             instance-labelled frame images
    ├── evidence/
    │   └── station_001/
    │       ├── annotated.jpg           cropped station with bboxes
    │       └── masks/                  SAM2 mask PNGs (if USE_SAM2=true)
    ├── scene/
    │   ├── stella_output/
    │   │   ├── trajectory.json         camera poses keyed by frame name
    │   │   ├── frame_trajectory.tum
    │   │   ├── keyframe_trajectory.tum
    │   │   ├── map.msg
    │   │   ├── pointcloud.ply
    │   │   ├── camera_frames_spheres.ply
    │   │   └── camera_keyframes_spheres.ply
    │   ├── frame_analyses.json         per-station Gemini VQA results
    │   └── site_synthesis.json         Gemini narrative site report
    ├── report/
    │   ├── site_report.html
    │   ├── site_report.pdf
    │   ├── progress_assessment.json
    │   ├── progress_report.html
    │   └── progress_report.pdf
    ├── report_status.json              report generation stage + artifact flags
    ├── logs/
    │   └── process.jsonl               timed events for every tool and stage
    └── ai/
        └── agent_sessions/
            └── {uuid}.jsonl            chat session turn history
```

**Important:** deleting `siglip_cache/` forces full re-embedding. Deleting `scene/stella_output/` forces a SLAM re-run on the next site report. Deleting `latest_evidence.json` does not affect any history.

---

### A14. Client PDF builders

**Files:** `spatial-app/ChangeAnalysis-Report/`

These are standalone scripts for generating polished, Maaksons-branded PDFs for client delivery. They are **not** connected to the FastAPI backend; you run them manually after a pipeline run.

#### `generate_site_report.py` — Site Condition Report (single walk)

Reads a completed spatial-app run's `scene/` folder and produces a "Site Condition Report" PDF.

```bash
cd spatial-app/ChangeAnalysis-Report
python generate_site_report.py \
  --run-dir ../outputs/run_1785497738468 \
  --out-dir . \
  --metadata report_metadata.json
```

**Input it reads from the run:**
- `scene/frame_analyses.json` — per-station Gemini findings
- `scene/site_synthesis.json` — narrative site report
- `evidence/{station_id}/annotated.jpg` — station photos

**Output:** `Site_Condition_Report.pdf`

**PDF structure:** Cover → Table of Contents → Executive Summary → Methodology → Per-station pages (annotated photo + objects/activities/materials/issues/severity per station) → Thematic wrap-up. No pipeline jargon (VPR, SigLIP, EDM, etc.); only findings.

#### `generate_client_pdf.py` — Site Visual Progress Report (scan-to-scan)

Reads a vpa-pipeline run's `ai/` folder. Produces an identical format to the same script in `vpa-pipeline/ChangeAnalysis-Report/` (they are the same script, just in a different location as an alternate entry point).

```bash
cd spatial-app/ChangeAnalysis-Report
python generate_client_pdf.py \
  --ai-dir ../../vpa-pipeline/data/runs/<run_id>/ai \
  --out-dir . \
  --metadata report_metadata.json
```

**Output:** `Site_Visual_Progress_Report.pdf`

Edit `report_metadata.json` (project name, dates, logo toggles) before generating either PDF. The baked branding assets (logos, template HTML) live in `assets/` and `site_report_html/`.

---

### A15. Configuration reference

`spatial-app/.env.example` documents every variable. The most important ones:

| Variable | Default | What it controls |
|----------|---------|-----------------|
| `GEMINI_API_KEY` | *(required)* | Google Gemini access |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Model for detection + VQA |
| `AGENT_MODEL` | `gemini-2.0-flash` | Model for the chat agent |
| `DETECT_MAX_FRAMES` | `5` | Hard budget: max frames sent to Gemini per detection call |
| `RETRIEVAL_TOP_K` | `20` | How many frames SigLIP retrieves per query |
| `USE_EDM` | `false` | Whether to run deep metric instance tracking |
| `FRAME_STRIDE_SECONDS` | `3` | How often to extract keyframes from video |
| `SCENE_SAMPLE_FRAMES` | `8` | How many walk stations for the site report |
| `STELLA_PIPELINE_DIR` | `../vpa-pipeline/...` | Where the vpa-pipeline export scripts are (pre-set in consolidated repo) |
| `USE_SAM2` | `false` | Whether to overlay SAM2 segmentation masks on report evidence |
| `WORK_DIR` | `outputs` | Where all run data is written |

---

<a name="part-b--vpa-pipeline"></a>
## Part B — vpa-pipeline: Scan-Comparison Pipeline

---

### B1. What vpa-pipeline does

vpa-pipeline takes *two* 360-degree video walks of the same construction site recorded at different times and produces a structured before/after change analysis. The two walks are aligned geometrically using SLAM so that the "before" camera frame and the "after" camera frame in each matched pair are looking at the same physical location.

This is fundamentally different from spatial-app's comparison feature (`compare/`) which is text-only. vpa-pipeline does actual 3D geometric alignment — it builds real SLAM maps of both walks, finds the Sim(3) transform that relates them, and then matches keyframes by visual similarity *within a pose-consistent corridor*. This produces much more reliable "before/after" pairs at a cost: it requires GPU, Docker, and significant computation time.

The pipeline runs in three sequential "zones":

- **Zone A (Stella SLAM):** Build independent SLAM maps for both walks. Localize walk 1 images inside walk 2's map. Compute the Sim(3) transform between the two coordinate systems. Export the aligned bundle.
- **Zone B (DINOv2 Matching):** Use DINOv2 visual features to find pairs of keyframes across both scans that are visually similar *and* geometrically close (within a pose-gated band). Compute SSIM change statistics per pair.
- **Zone C (Gemini AI):** Enrich matched pairs with trajectory and station metadata. Run Gemini VQA on each pair. Generate a full site change report (Markdown → HTML → PDF). Optionally run SAM2 on detected boxes. Provide an interactive agent chat.

---

### B2. Setup and first run

**Prerequisites:**
- Docker + NVIDIA Container Toolkit (required for all zones)
- `GEMINI_API_KEY` for Zone C

**Build all Docker images (once):**
```bash
cd vpa-pipeline
./scripts/build_images.sh
```

This builds four images (see [B section on Docker images](#docker-images)).

**Configure:**
```bash
cp vpa-pipeline/.env.example vpa-pipeline/.env
# Set GEMINI_API_KEY at minimum; adjust PROJECT_NAME, SCAN1_LABEL, SCAN2_LABEL for report headers
```

**Prepare inputs:**
```bash
mkdir -p vpa-pipeline/data/incoming/my-run-001
# Copy scan videos:
cp /path/to/scan1.mp4 vpa-pipeline/data/incoming/my-run-001/scan1.mp4
cp /path/to/scan2.mp4 vpa-pipeline/data/incoming/my-run-001/scan2.mp4
# Copy and edit the meta.json template:
cp vpa-pipeline/data/incoming/_example/meta.json vpa-pipeline/data/incoming/my-run-001/meta.json
# Edit: set run_id to "my-run-001" and frame_skip to 15 (or a value that gives ~10-15 fps → 1fps for SLAM)
```

`meta.json` only controls `run_id` and `frame_skip` for Zone A. All other knobs (report labels, Gemini models, matching thresholds) come from `.env`.

**Or use the seed helper** (if standard scan videos are nearby):
```bash
cd vpa-pipeline && ./scripts/seed_incoming.sh my-run-001
```

**Run the full pipeline:**
```bash
cd vpa-pipeline
./scripts/run_e2e.sh my-run-001
```

This runs Zone A → B → C in sequence. With GPU and typical construction-site videos (~30 minutes each), Zone A takes 30–90 minutes, Zone B takes 5–15 minutes, Zone C takes 5–20 minutes depending on the number of pairs and SAM2.

**Chat on the result:**
```bash
cd vpa-pipeline
./scripts/chat.sh my-run-001
```

---

### B3. Zone A — Stella SLAM alignment

**Files:** `vpa-pipeline/workers/stella/run_stella.sh`, `vpa-pipeline/vslam/kodifly/`  
**Docker image:** `stella_vslam-iridescence:latest`

Zone A is the geometry engine. It builds real 3D SLAM maps of both walks and computes the mathematical transform that aligns them.

#### What Stella VSLAM does

Stella VSLAM is an open-source feature-based visual SLAM system. For equirectangular 360-degree cameras, it uses ORB feature extraction and matching to build a sparse 3D map of the environment and track the camera's trajectory through it.

The ORB vocabulary file (`vpa-pipeline/vslam/vocab/orb_vocab.fbow`) is required — it is the pre-computed visual vocabulary that Stella uses for loop closure detection.

The camera configuration YAML (`vpa-pipeline/vslam/kodifly/camera_dense.yaml`) describes the equirectangular projection parameters, distortion model, and image resolution. This must match the input videos exactly.

#### Zone A sub-steps (inside `align_scans_via_localization.sh`)

1. **SLAM scan2 (reference):** Run Stella on scan2 video → build the reference map + trajectory.
2. **SLAM scan1 (source):** Run Stella on scan1 video → build scan1's own independent map + trajectory.
3. **Localize scan1 images in scan2 map:** Re-run scan1 keyframes through the *scan2* map's loop-closure system. This produces for each scan1 keyframe a best-guess location *in scan2's coordinate frame*.
4. **Compute Sim(3) transform:** From the top-K successfully localized keyframe pairs, compute the 3D similarity transform (rotation + translation + scale) that maps scan1 coordinate space into scan2 coordinate space. Outliers are rejected; the final Sim(3) is written to the run.
5. **Export aligned bundle:** Apply the Sim(3) to all scan1 camera poses. Export the aligned keyframe poses, point cloud, and camera sphere PLYs to `stella/scan1_final/`. This is the output Zone B consumes.

#### Output of Zone A

```
data/runs/{run_id}/stella/
├── scan1/                    scan1 individual SLAM outputs (map, trajectory)
├── scan2/                    scan2 individual SLAM outputs
├── scan1_in_scan2/           localization results (scan1 images in scan2 map)
└── scan1_final/
    ├── manifest.json         presence of this file signals Zone A is done
    ├── aligned/
    │   ├── run1_keyframe_trajectory.tum    scan1 poses in scan2 frame
    │   ├── run2_keyframe_trajectory.tum    scan2 poses
    │   ├── run1_pointcloud.ply             scan1 landmarks (aligned)
    │   └── run2_pointcloud.ply             scan2 landmarks
    └── spheres/
        ├── run1_camera_keyframes_spheres.ply
        └── run2_camera_keyframes_spheres.ply
```

**Skip Zone A** if it has already run: `./scripts/run_e2e.sh my-run-001 --skip-stella`  
**Force re-run:** `FORCE_STELLA=1 ./scripts/run_e2e.sh my-run-001`

---

### B4. Zone B — DINOv2 visual place recognition and matching

**Files:** `vpa-pipeline/packages/matching/`  
**Docker image:** `vpa-pipeline-matching:latest`  
**Entry point:** `packages/matching/run_matching.py`

Zone B reads the Zone A aligned trajectories and finds pairs of keyframes (one from scan1, one from scan2) that show the same physical location of the site.

#### How it works

1. **DINOv2 feature extraction:** Encode every keyframe from both scans using DINOv2 (a self-supervised ViT model trained for dense visual correspondences). Unlike SigLIP which is semantic, DINOv2 is better at recognising the same physical scene from a different viewing angle — ideal for scan-to-scan matching.

2. **Cosine similarity retrieval (VPR):** For each scan2 keyframe, find the most visually similar scan1 keyframe using DINOv2 cosine similarity. This is Visual Place Recognition (VPR) — the core of how the system finds "before" and "after" views of the same spot.

3. **Pose-band gating (no-DTW):** The aligned trajectories from Zone A mean we know approximately where each camera was in 3D space. A pose gate rejects matched pairs where the two cameras are too far apart spatially — this prevents false matches where two frames look visually similar but are actually from different parts of the site. This is the "no-DTW" version: a simpler, more robust approach than the original dynamic time warping method.

4. **Confidence filtering:** Pairs below `CONF_PAIR_MIN` threshold (default 0.35) are discarded. Pairs above it are ranked by confidence and the top `TARGET_SITE_PAIRS` (default 6) are selected.

5. **SSIM change statistics:** For each accepted pair, compute SSIM (Structural Similarity Index) between the scan1 and scan2 frames. Low SSIM = more visual change. This provides a quantitative change score per pair.

#### Output of Zone B

```
data/runs/{run_id}/
├── step1_trajectory_stats.json         trajectory stats (frame counts, spacing)
├── step2_vpr_retrieval.json            raw VPR similarity matrix
├── step3_aligned_pairs.json            confident before/after frame pairs
│                                       [{pair_id, scan1_frame, scan2_frame,
│                                         vpr_score, ssim, pose_distance_m, ...}]
├── step5_baseline_comparison.json      SSIM stats across all pairs
└── figures/
    ├── vpr_similarity_heatmap.png
    ├── trajectory_comparison.png
    └── ssim_per_pair.png
```

---

### B5. Zone C — Gemini report and agent chat

**Files:** `vpa-pipeline/packages/vpa_ai/`  
**Docker image:** `vpa-pipeline-site-report:latest`  
**Entry point:** `vpa-ai` CLI (installed inside the Docker image)

Zone C takes the matched pairs from Zone B and builds the final deliverable: a Gemini-powered change analysis report.

#### Step 1: Enrich pairs

`vpa-ai enrich` reads `step3_aligned_pairs.json` and adds trajectory metadata (station labels A–L, walk fraction, camera xyz positions) and exports a sparse PLY of matched-pair station positions. Output: `step3_aligned_pairs_enriched.json` and `figures/matched_pair_station_trajectory.ply`.

#### Step 2: Gemini VQA per pair

For each confident pair, Gemini is shown the scan1 and scan2 frames side-by-side and asked to describe what changed. It returns structured per-pair findings: severity (0–5), key changes observed, materials added/removed, equipment present, issues flagged. Optional SAM2 segmentation is run on detected bounding boxes to produce masked evidence images.

Results are written to `ai/pair_vqa/` (one JSON per pair) and annotated evidence images to `ai/evidence/{pair_id}/`.

#### Step 3: Site report generation

`vpa-ai site-report` synthesises all per-pair VQA results into a coherent narrative. Gemini produces an executive summary, key findings, per-station analysis, and overall site condition assessment. This is written as:
- `ai/site_change_report.md` — Markdown source
- `ai/site_change_report.html` — rendered HTML
- `ai/site_change_report.json` — structured version with sections/findings for programmatic access
- `ai/site_change_report.pdf` — final PDF (via ReportLab, if installed)

#### Agent chat — `vpa-ai chat`

`./scripts/chat.sh my-run-001` opens an interactive REPL against the run's results. The agent has three tools:

| Tool | Needs | Does |
|------|-------|------|
| `generate_site_report` | `step3_aligned_pairs.json` + Stella bundle | Runs Gemini report on all pairs |
| `query_pair` | pair_id + question | Asks Gemini a specific question about one before/after pair |
| `get_visual_evidence` | pair_id | Returns annotated evidence images for a pair (generates on-demand if not cached) |

In-chat commands: `/pairs` (list all confident pairs), `/reset` (clear history), `/help`, `/exit`.

Session logs: `data/runs/{run_id}/ai/agent_sessions/*.jsonl`

---

### B6. Run inputs and outputs

#### Input structure

```
vpa-pipeline/data/incoming/{run_id}/
├── scan1.mp4          earlier walk video (equirectangular 360°)
├── scan2.mp4          later walk video
└── meta.json          { "run_id": "my-run-001", "frame_skip": 15 }
```

Template: `vpa-pipeline/data/incoming/_example/meta.json`

#### Full output structure

```
vpa-pipeline/data/runs/{run_id}/
├── inputs/                             copy of incoming/
├── stella/                             Zone A outputs
│   ├── scan1/, scan2/                  individual SLAM outputs
│   ├── scan1_in_scan2/                 localization results
│   └── scan1_final/                    aligned export bundle
├── step1_trajectory_stats.json
├── step2_vpr_retrieval.json
├── step3_aligned_pairs.json            Zone B output
├── step3_aligned_pairs_enriched.json   Zone C enrich step
├── step4_pair_stations.ply
├── step5_baseline_comparison.json
├── figures/
├── ai/
│   ├── site_change_report.md
│   ├── site_change_report.html
│   ├── site_change_report.json
│   ├── site_change_report.pdf
│   ├── pair_vqa/                       per-pair Gemini findings
│   └── evidence/
│       └── {pair_id}/
│           ├── scan1_annotated.jpg
│           └── scan2_annotated.jpg
├── logs/
│   ├── process.log                     human-readable timed log
│   └── process.jsonl                   structured event log
└── status.json
```

#### Resume / partial runs

```bash
# Resume from Zone B onward (Zone A already done):
./scripts/run_e2e.sh my-run-001 --from-stage matching

# Resume from Zone C enrich step:
./scripts/run_e2e.sh my-run-001 --from-stage enrich

# Re-run only the Gemini report:
./scripts/run_e2e.sh my-run-001 --from-stage site_report

# Skip Zone A explicitly:
./scripts/run_e2e.sh my-run-001 --skip-stella

# Skip Zone B:
./scripts/run_e2e.sh my-run-001 --skip-matching

# Skip the report (matching + enrich only):
./scripts/run_e2e.sh my-run-001 --skip-report

# Force Zone A re-run even if output exists:
FORCE_STELLA=1 ./scripts/run_e2e.sh my-run-001
```

#### Demo path (no GPU, no new videos)

```bash
cd vpa-pipeline
./scripts/bootstrap_demo_run.sh demo   # copies pre-computed Zone B outputs
./scripts/chat.sh demo                 # starts Zone C chat against them
```

---

### B7. Client PDF builder

**Files:** `vpa-pipeline/ChangeAnalysis-Report/`

`generate_client_pdf.py` reads a completed vpa-pipeline run's `ai/` folder and produces a branded "Site Visual Progress Report" PDF for client delivery. It strips all pipeline jargon and presents findings as a polished deliverable.

```bash
cd vpa-pipeline/ChangeAnalysis-Report
python generate_client_pdf.py \
  --ai-dir ../data/runs/my-run-001/ai \
  --out-dir . \
  --metadata report_metadata.json
```

**Input it reads:**
- `ai/site_change_report.json` — section text, executive summary, per-pair findings, severity, bboxes
- `ai/evidence/{pair_id}/scan1_annotated.jpg` and `scan2_annotated.jpg` — side-by-side evidence photos

**Output:** `Site_Visual_Progress_Report.pdf`

**PDF structure:** Cover → TOC → Executive Summary → How to Read → Coverage map → Key Findings → Per-station pages (A, B, … L) with side-by-side before/after photos, severity badge, change description, materials/equipment/issues noted.

Edit `report_metadata.json` to set project name, walk dates, logo toggles before generating. The branding assets (logos) live in `assets/`.

---

### B8. Configuration reference

`vpa-pipeline/.env.example` documents every variable. The most important ones:

| Variable | Default | What it controls |
|----------|---------|-----------------|
| `GEMINI_API_KEY` | *(required)* | Google Gemini access for Zone C |
| `GEMINI_MODEL` | `gemini-3-flash-preview` | Model for VQA and report generation |
| `TARGET_SITE_PAIRS` | `6` | How many matched pairs to keep for the report |
| `CONF_PAIR_MIN` | `0.35` | Minimum VPR confidence score to accept a pair |
| `FRAME_SKIP` | `15` | Frame stride for Zone A SLAM input (higher = fewer frames, faster SLAM) |
| `USE_SAM2` | `true` | Whether to run SAM2 segmentation on Gemini bbox evidence |
| `HF_TOKEN` | *(empty)* | Required if `USE_SAM2=true` (for model download) |
| `STELLA_DOCKER_IMAGE` | `stella_vslam-iridescence:latest` | Zone A SLAM image |
| `VPA_DATA_ROOT` | `/data` | Container-internal mount point for the `data/` directory |
| `PROJECT_NAME` | `Maaksons construction site` | Report header label |
| `SCAN1_LABEL` / `SCAN2_LABEL` | *(empty)* | Walk date labels in the generated report |

**Docker images:**

| Image | Zone | Build command |
|-------|------|--------------|
| `stella_vslam-iridescence:latest` | A | `docker compose --profile build build stella` |
| `vpa-pipeline-stella-tools:latest` | A (export) | `docker compose --profile build build stella-tools` |
| `vpa-pipeline-matching:latest` | B | `docker compose build matching` |
| `vpa-pipeline-site-report:latest` | C | `docker compose build site-report` (or `./scripts/build_images.sh`) |

Build all at once: `cd vpa-pipeline && ./scripts/build_images.sh`

---

## 6. How the two pipelines connect

There are two points where spatial-app directly depends on vpa-pipeline's files:

#### 1. Stella SLAM engine

spatial-app's Phase 3 (scene understanding) uses Stella VSLAM. Rather than bundling a copy, it references the Stella Docker image and the Python export scripts from vpa-pipeline:

```python
# spatial-app/scene_understanding/stella_runner.py
_DEFAULT_PIPELINE_CANDIDATES = (
    Path(__file__).resolve().parents[2] / "vpa-pipeline" / "vslam" / "kodifly" / "pipeline",
    ...
)
```

The Docker image (`stella_vslam-iridescence:latest`) is shared. It is built once from `vpa-pipeline/` and reused by both pipelines.

You control these paths via `spatial-app/.env`:
```
STELLA_PIPELINE_DIR=../vpa-pipeline/vslam/kodifly/pipeline
STELLA_VOCAB_DIR=../vpa-pipeline/vslam/vocab
```
(These are pre-set correctly in the consolidated repo.)

#### 2. Client PDF cross-reference

`spatial-app/ChangeAnalysis-Report/generate_client_pdf.py` reads from a vpa-pipeline run's `ai/` folder. Its default `--ai-dir` points to `../../vpa-pipeline/data/runs/maaksons-gf/ai`. Both `generate_client_pdf.py` scripts (in both ChangeAnalysis-Report folders) produce identical output — they are the same script available from two locations.

**Summary of dependencies:**

```
vpa-pipeline/vslam/vocab/           ← used by spatial-app Stella runner
vpa-pipeline/vslam/kodifly/pipeline ← used by spatial-app geometry export
vpa-pipeline/data/runs/{id}/ai/     ← read by both generate_client_pdf.py scripts

spatial-app does NOT modify anything inside vpa-pipeline/.
vpa-pipeline is fully self-contained and has no dependencies on spatial-app.
```

---

## 7. Data shapes quick reference

### `instances.json` (spatial-app Phase 2 output)
```json
{
  "totals": { "instances": 2, "by_category": { "mobile_crane": 2 } },
  "instances": [{
    "instance_id": "mobile_crane_fb_001",
    "display_name": "Mobile Crane FB 001",
    "category": "mobile_crane",
    "detection_count": 3,
    "best": { "frame": "frame_00020.jpg", "bbox_xyxy": [0.1, 0.2, 0.4, 0.8], "confidence": 0.99 },
    "frames": [...]
  }]
}
```

### `site_synthesis.json` (spatial-app Phase 3 output)
```json
{
  "report_text": "## Executive Summary\n...",
  "n_stations": 8,
  "coverage_fraction": 0.95,
  "high_severity_count": 1
}
```

### `change_analysis.json` (spatial-app compare output)
```json
{
  "summary": "...",
  "severity_delta": 1,
  "added": ["..."],
  "removed": ["..."],
  "increased_activity": ["..."],
  "key_changes": [{
    "category": "equipment",
    "title": "Mobile crane on site",
    "detail": "...",
    "direction": "added"
  }],
  "earlier_run_id": "run_aaa",
  "later_run_id": "run_bbb"
}
```

### `progress_assessment.json` (spatial-app workplan output)
```json
{
  "overall_pct": 42,
  "summary": "...",
  "drivers": ["..."],
  "gaps": ["..."],
  "milestones": [{
    "id": "m_structural_steel",
    "status": "in_progress",
    "progress_pct": 60,
    "confidence": 0.8,
    "criteria_results": [
      { "criterion": "Steel columns visible", "verdict": "met", "note": "..." }
    ]
  }]
}
```

### `step3_aligned_pairs.json` (vpa-pipeline Zone B output)
```json
[{
  "pair_id": "pair_A",
  "scan1_frame": "keyframe_00120.jpg",
  "scan2_frame": "keyframe_00145.jpg",
  "vpr_score": 0.87,
  "ssim": 0.62,
  "pose_distance_m": 1.2,
  "station_label": "A"
}]
```

### `site_change_report.json` (vpa-pipeline Zone C output)
```json
{
  "executive_summary": "...",
  "sections": [{
    "station": "A",
    "scan1_frame": "...",
    "scan2_frame": "...",
    "severity": 3,
    "findings": "...",
    "materials": ["..."],
    "equipment": ["..."],
    "issues": ["..."],
    "bboxes_scan1": [...],
    "bboxes_scan2": [...]
  }]
}
```

---

## 8. Troubleshooting

### spatial-app

| Issue | Likely cause | Fix |
|-------|-------------|-----|
| SigLIP slow on first run | Building embedding cache for all frames | Wait — subsequent queries are instant |
| Detection returns nothing | Object not in the video, or SigLIP score too low | Check `retrieved_frames.json` for scores; lower `RETRIEVAL_SCORE_MIN` |
| Site report fails: Docker error | Stella image not built or GPU not available | Run `docker images | grep stella`; check NVIDIA Container Toolkit |
| Site report falls back to synthetic trajectory | Docker unavailable or Stella SLAM failed | Check `scene/stella_output/` for error files; verify GPU |
| Workplan Assess button greyed out | Site report (Phase 3) not completed for this run | Generate site report first via Chat or Report tab |
| Frontend shows stale data | React state not refreshed | Dashboard polls every 5s; hard-refresh browser if needed |
| `outputs/` not writable | Permission issue | Check symlink target: `ls -la spatial-app/outputs` |

### vpa-pipeline

| Issue | Likely cause | Fix |
|-------|-------------|-----|
| Stella fails immediately | Docker image not built | `cd vpa-pipeline && ./scripts/build_images.sh` |
| Stella fails mid-SLAM | GPU OOM or vocab file missing | Check `vpa-pipeline/vslam/vocab/orb_vocab.fbow` exists |
| Zone B matching produces 0 pairs | Zone A failed silently | Check `data/runs/{id}/stella/scan1_final/manifest.json` exists |
| Zone B produces low-confidence pairs only | Videos too dissimilar, or wrong frame_skip | Adjust `CONF_PAIR_MIN` lower, or check scan ordering in `meta.json` |
| Zone C chat fails: pairs not found | Enrich step not run | `./scripts/run_e2e.sh my-run-001 --from-stage enrich` |
| Docker build DNS errors | Offline environment | `./scripts/fetch_wheels.sh` then `docker build --network=host ...` |
| PDF generation fails | ReportLab not installed inside container | Rebuild `vpa-pipeline-site-report` image |

### Path-related (consolidated repo)

| Issue | Likely cause | Fix |
|-------|-------------|-----|
| spatial-app can't find Stella vocab | `STELLA_VOCAB_DIR` not set | Confirm `vpa-pipeline/vslam/vocab/orb_vocab.fbow` exists; set `STELLA_VOCAB_DIR` in `spatial-app/.env` |
| `generate_client_pdf.py` can't find `ai/` | Wrong `--ai-dir` path | Pass `--ai-dir vpa-pipeline/data/runs/<run_id>/ai` explicitly |
| `outputs/` or `data/runs/` is a broken symlink | Original source moved | Check symlink targets: `ls -la spatial-app/outputs` and `ls -la vpa-pipeline/data/runs` |
