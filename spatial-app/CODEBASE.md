# Spatial GPT -- Codebase Reference

This document covers the full scope and implementation of the Spatial GPT repository. After reading it you should understand what the system does, how data flows through it, where each piece of code lives, and how to configure and run everything. It is written for engineers who are new to the codebase but already comfortable with Python, TypeScript, and REST APIs.

---

## Table of contents

1. [What the system does](#1-what-the-system-does)
2. [Repository layout](#2-repository-layout)
3. [How to run it](#3-how-to-run-it)
4. [Environment variables reference](#4-environment-variables-reference)
5. [Phase 0 -- Query understanding](#5-phase-0----query-understanding)
6. [Phase 1 -- Frame extraction and SigLIP retrieval](#6-phase-1----frame-extraction-and-siglip-retrieval)
7. [Phase 2 -- Gemini detection, counting, and locate](#7-phase-2----gemini-detection-counting-and-locate)
8. [Phase 3 -- Stella SLAM, station analysis, and site report](#8-phase-3----stella-slam-station-analysis-and-site-report)
9. [The chat agent](#9-the-chat-agent)
10. [Workplan and progress assessment](#10-workplan-and-progress-assessment)
11. [Scan comparison (change analysis)](#11-scan-comparison-change-analysis)
12. [Report generation](#12-report-generation)
13. [Backend API layer](#13-backend-api-layer)
14. [Frontend](#14-frontend)
15. [Run workspace on disk](#15-run-workspace-on-disk)
16. [Logging and audit trail](#16-logging-and-audit-trail)
17. [Public access via ngrok](#17-public-access-via-ngrok)
18. [Data shapes quick reference](#18-data-shapes-quick-reference)

---

## 1. What the system does

Spatial GPT is a chat-first construction-site intelligence platform. Its primary input is a 360-degree equirectangular walk video (or a folder of such frames). From that input it can:

- Answer natural language questions about what is on site ("How many mobile cranes?", "Is there scaffolding?", "Where are the rebar bundles?")
- Count specific object types using either deep metric tracking (EDM) or single-frame detection
- Generate a full narrative site report backed by real camera poses (Stella VSLAM)
- Assess a project schedule (workplan) against what was observed in a scan
- Compare two scans and produce a change analysis report

Everything above is accessible through a React UI backed by FastAPI and driven by Gemini function calling. There is also a CLI entry point for batch runs.

---

## 2. Repository layout

```
/
+-- backend/                  FastAPI application
|   +-- main.py
|   +-- routes/
|       +-- runs.py           scan/run lifecycle, chat, logs
|       +-- reports.py        site and progress report serving
|       +-- workplan.py       schedule upload, expand, assess
|       \-- compare.py        scan-vs-scan comparison
+-- agent/                    Gemini function-calling agent
|   +-- orchestrator.py
|   +-- tools.py
|   +-- system_prompt.py
|   +-- session.py
|   \-- logging.py
+-- pipeline/                 Core vision stages
|   +-- stages.py             shared stage functions used by agent tools
|   +-- orchestrator.py       CLI/batch routing
|   +-- query_parser.py       Phase 0: NL -> vocab label
|   +-- frame_extractor.py    video/dir -> JPEG keyframes
|   +-- siglip_retriever.py   Phase 1: SigLIP embedding + top-K
|   +-- gemini_detector.py    Phase 2: Gemini bbox detection
|   +-- window_builder.py     temporal windows for EDM
|   +-- overlays.py           bbox annotation onto frames
|   +-- geometry.py           box math utilities
|   \-- edm/                  EDM deep metric tracking
|       +-- edm_matcher.py
|       +-- edm_tracker.py
|       +-- edm_transforms.py
|       \-- model.pt
+-- scene_understanding/      Phase 3: Stella + station VQA
|   +-- stella_runner.py
|   +-- trajectory_sampler.py
|   +-- frame_analyzer.py
|   +-- site_synthesizer.py
|   \-- prompts.py
+-- compare/                  Cross-scan change analysis
|   +-- analyze.py
|   +-- store.py
|   \-- report.py
+-- workplan/                 Schedule management
|   +-- store.py
|   +-- expand.py
|   +-- assess.py
|   \-- audit.py
+-- report/                   HTML/PDF generation
|   +-- html_report.py
|   +-- pdf_report.py
|   +-- progress_report.py
|   +-- evidence_crops.py
|   \-- sam2_helper.py
+-- frontend/                 React + Vite UI
|   +-- src/
|   |   +-- App.tsx
|   |   +-- pages/
|   |   |   +-- Dashboard.tsx
|   |   |   +-- RunDetail.tsx
|   |   |   \-- Workplan.tsx
|   |   \-- components/
|   |       +-- ProgressInsights.tsx
|   |       +-- ChangeInsights.tsx
|   |       \-- CompareScansDrawer.tsx
|   \-- vite.config.ts
+-- configs/                  Stella camera configs
|   +-- equirectangular_1920.yaml
|   \-- equirectangular_3840.yaml
+-- construction_site_object_vocabulary.json
+-- run_pipeline.py           CLI entry point
+-- requirements.txt
+-- .env.example
\-- scripts/
    \-- start_ngrok.sh
```

`outputs/` is the runtime workspace -- everything written at run time lives there and is gitignored.

---

## 3. How to run it

### Prerequisites

- Python >= 3.10, CUDA-capable GPU recommended (SigLIP and EDM use it)
- Node 18+
- Docker (for Stella SLAM and geometry export)
- `GEMINI_API_KEY` set in `.env`

### Install

```bash
pip install -r requirements.txt
cd frontend && npm install
```

### Start services

```bash
# Terminal 1 -- FastAPI backend
uvicorn backend.main:app --reload --port 8000

# Terminal 2 -- Vite frontend
cd frontend && npm run dev
```

Open `http://localhost:5173`.

### CLI batch mode

```bash
python run_pipeline.py \
  --input /path/to/video.mp4 \
  --query "How many mobile cranes?" \
  --work-dir outputs
```

Flags: `--no-scene` (skip Stella), `--no-report` (skip HTML/PDF), `--run-id` (name the output directory).

---

## 4. Environment variables reference

Copy `.env.example` to `.env` and fill in your values. The backend calls `load_dotenv()` once at startup; restart uvicorn after any change.

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | *(required)* | Google Gemini key |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Model for detection, analysis, agent |
| `GEMINI_TEMPERATURE` | `0.5` | Generation temperature |
| `GEMINI_MAX_IMAGE_SIDE` | `1280` | Resize longest side before sending to Gemini |
| `GEMINI_JPEG_QUALITY` | `85` | JPEG quality for Gemini payloads |
| `GEMINI_WORKERS` | `4` | Concurrent Gemini HTTP calls |
| `GEMINI_MAX_RETRIES` | `5` | Retry attempts on 429/5xx |
| `GEMINI_RETRY_BASE_SECONDS` | `2` | Exponential backoff base |
| `GEMINI_TIMEOUT_SECONDS` | `120` | Per-request timeout |
| `AGENT_MODEL` | `gemini-2.0-flash` | Gemini model for the chat agent |
| `AGENT_MAX_ITERATIONS` | `3` | Max tool-calling loops per chat turn |
| `RETRIEVAL_SCORE_MIN` | `0.05` | SigLIP score below which retrieval is "degraded" |
| `RETRIEVAL_TOP_K` | `20` | SigLIP frames retrieved per query |
| `SIGLIP_MODEL` | `ViT-SO400M-14-SigLIP-384` | open_clip model identifier |
| `SIGLIP_DEVICE` | `cuda` | PyTorch device for SigLIP |
| `DETECT_MAX_FRAMES` | `5` | Max frames sent to Gemini for detection per tool call |
| `USE_EDM` | `false` | `true` = full EDM temporal tracking; `false` = detection-only fallback |
| `FRAME_STRIDE_SECONDS` | `3` | Keyframe extraction interval |
| `FRAME_MAX_SIDE` | `1920` | Max frame dimension on extraction |
| `FRAME_JPEG_QUALITY` | `85` | JPEG quality on disk |
| `WINDOW_GAP_THRESHOLD` | `5` | Frame gap that splits an EDM window |
| `EDM_WINDOW_EXPANSION` | `2` | Extra frames added each side of a window |
| `EDM_CHECKPOINT` | `pipeline/edm/model.pt` | EDM model weights path |
| `EDM_DEVICE` | `cuda` | PyTorch device for EDM |
| `EDM_IOU_THRESH` | `0.05` | IoU threshold for EDM match acceptance |
| `EDM_CENTER_THRESH` | `0.2` | Centre-distance threshold |
| `EDM_CERT_THRESH` | `0.02` | Certainty threshold |
| `EDM_CROSS_WINDOW_MERGE_IOU` | `0.3` | IoU for merging across windows |
| `SCENE_SAMPLE_FRAMES` | `8` | Number of walk stations for site report |
| `STELLA_DOCKER_IMAGE` | `stella_vslam-iridescence:latest` | SLAM container |
| `STELLA_VOCAB_DIR` | *(empty)* | Dir containing `orb_vocab.fbow` |
| `STELLA_CAMERA_YAML` | *(auto)* | Override camera config; auto-picked by resolution |
| `STELLA_VIDEO_FRAME_SKIP` | `5` | Frame stride fed to Stella video SLAM |
| `STELLA_TOOLS_IMAGE` | `vpa-pipeline-stella-tools:latest` | Container for pointcloud/sphere export |
| `STELLA_PIPELINE_DIR` | *(auto-searched)* | Dir containing `export_map.py` |
| `STELLA_FORCE` | *(empty)* | Set to `1` to re-run SLAM even if cached |
| `USE_SAM2` | `false` | Enable SAM2 mask generation in evidence crops |
| `HF_TOKEN` | *(empty)* | HuggingFace token for SAM2 model download |
| `WORK_DIR` | `outputs` | Root directory for all run output |
| `NGROK_AUTHTOKEN` | *(empty)* | ngrok agent token |
| `NGROK_URL` | *(empty)* | Fixed ngrok subdomain |
| `NGROK_PORT` | `5173` | Local port to tunnel |

---

## 5. Phase 0 -- Query understanding

**File:** `pipeline/query_parser.py`

Every analysis starts with understanding what the user is asking. A single Gemini call cross-references the user's natural language query against `construction_site_object_vocabulary.json` and returns a structured parse.

### Vocabulary

`construction_site_object_vocabulary.json` contains 43 labelled construction-site objects. Each entry has:

- `label` -- canonical machine identifier (e.g. `mobile_crane`, `rebar_bundle`)
- `description` -- visual description passed to Gemini for detection
- `counting_mode` -- one of `instance_track | stock_unit | presence | vlm_estimate`
- `retrieval_hard` -- boolean; `true` means SigLIP may not retrieve good hits (class is visually ambiguous at equirect scale)
- `retrieval_query` -- optional override SigLIP query text

**Counting modes:**
- `instance_track` -- distinct physical objects that can be tracked across frames (cranes, trucks, columns)
- `stock_unit` -- staged material assemblies (rebar bundles, cages, stacks)
- `presence` -- things better characterised by whether and where they are seen (slabs, walls, rubble)
- `vlm_estimate` -- open-ended quantity estimate from VLM when no discrete count applies

### `parse_query(question)`

Builds a prompt that includes the full vocabulary JSON, sends it to Gemini, and parses back:

```json
{
  "target_label": "mobile_crane",
  "description": "large wheeled/tracked lifting crane ...",
  "intent": "count",
  "counting_mode": "instance_track",
  "retrieval_hard": false,
  "retrieval_query": "mobile crane yellow red construction site"
}
```

`intent` is one of `count | locate | presence | show | report | evidence | other`.

`siglip_retrieval_query(label, description?)` returns the best short text string for SigLIP lookup -- preferring `retrieval_query` from vocab, then a formatted label+description.

---

## 6. Phase 1 -- Frame extraction and SigLIP retrieval

### Frame extraction -- `pipeline/frame_extractor.py`

`load_or_extract_keyframes(video_path, frames_dir, stride_seconds)` extracts JPEG keyframes from a video at the configured stride, or copies from a directory of frames. Results are `FrameInfo(name, path, index, timestamp_s)`. Frames are cached: if `frames/` already contains the expected number, extraction is skipped.

### SigLIP retrieval -- `pipeline/siglip_retriever.py`

`SigLIPRetriever` wraps `open_clip` (`ViT-SO400M-14-SigLIP-384` by default). On first use it encodes all frames from multiple yaw crops of each 360-degree image and saves a `.npy` index under `siglip_cache/`. Subsequent calls load the cache.

`retrieve(query_text, top_k, frames)` returns `List[RetrievalHit]` sorted by cosine similarity, each with `frame_name`, `score`, and `best_yaw_deg`.

`retrieve_top_k(ctx, query_text, top_k?, retrieval_hard?)` is the stage wrapper used by agent tools. It writes `retrieved_frames.json` and `latest_evidence.json`, and marks status `"degraded"` if the top score is below `RETRIEVAL_SCORE_MIN` or `retrieval_hard` is set.

---

## 7. Phase 2 -- Gemini detection, counting, and locate

**File:** `pipeline/stages.py` (stage functions), `pipeline/gemini_detector.py` (raw Gemini call)

All detection routes share a hard frame cap: only `DETECT_MAX_FRAMES` (default 5) are sent to Gemini regardless of how many SigLIP retrieved.

### `_detect_on_frames(ctx, frame_names, target_label, target_description)`

This is the single function that calls Gemini with images. It:

1. Clears prior detection artifacts (`overlays/`, `overlays_instances/`, `instances.json`) so the Detection tab always reflects the current query only.
2. Truncates `frame_names` to `DETECT_MAX_FRAMES`.
3. Sends each frame to `detect_objects()` concurrently via `GEMINI_WORKERS` threads.
4. Writes `raw_detections.json`, `detections.jsonl`, and bbox overlay images.
5. Publishes `latest_evidence.json` with per-frame evidence cards and cache-busted overlay URLs.

### `detect_objects()` -- `pipeline/gemini_detector.py`

Single frame -> Gemini vision call. Gemini returns bounding boxes in normalised 0-1000 coordinates. These are parsed into `DetectedInstance(category, bbox_xyxy, confidence)`.

### Count paths

**`count_instances_edm(ctx, target_label, target_description)`**

Intended for `instance_track` objects (cranes, trucks, etc.). Flow:

1. SigLIP retrieve -> optionally build temporal windows via `build_windows()` (`pipeline/window_builder.py`)
2. `_detect_on_frames()` on window frames
3. If `USE_EDM=true`: feed detections into `MultiWindowTracker` -> `EDMMatcher` (deep metric matching) -> merged instance list with cross-window deduplication
4. If `USE_EDM=false`: detection-only fallback, one instance per detection cluster

Writes `instances.json` with structure `{totals, instances[{instance_id, display_name, category, detection_count, best, frames}]}`.

**EDM internals -- `pipeline/edm/`**

`EDMMatcher` uses a pretrained deep metric model (`model.pt`) to match detection crops across frames. `MultiWindowTracker` manages one `WindowTracker` per temporal window, feeds `RawDetection` objects per frame, and calls `multi.merged_instances_payload()` to produce the final list. Cross-window merges use IoU on projected bounding boxes.

**`count_stock_units(ctx, target_label, target_description)`**

For `stock_unit` objects. No temporal tracking. Retrieves top frames, detects, counts the densest single-frame box count as a conservative estimate of distinct units on site.

**`presence_coverage(ctx, target_label, target_description)`**

For `presence` objects. Reports in how many retrieved frames the object is detected, with a station-based fallback if retrieval is degraded (searches `frame_analyses.json` text).

**`locate_object(ctx, target_label, target_description)`** *(also `answer_presence` as an alias)*

Used for both "is it there?" and "where is it?" questions. Retrieves top frames, detects, and returns:
- `present: bool` and `answer: "yes"|"no"`
- `location_text` -- human-readable summary
- `evidence[]` -- per-frame evidence cards with overlay URLs and optional camera pose notes

**`estimate_quantity(ctx, target_label, target_description, user_question)`**

For `vlm_estimate` objects. Sends frames as base64 inline with a single Gemini VLM call and asks for a rough count + confidence note. No bbox detection, purely a narrative estimate.

### Window builder -- `pipeline/window_builder.py`

`build_windows(hits, frames)` groups retrieved frames into temporal windows based on `WINDOW_GAP_THRESHOLD`. Each `WindowGroup` includes the hit frames plus `EDM_WINDOW_EXPANSION` frames each side for temporal context.

---

## 8. Phase 3 -- Stella SLAM, station analysis, and site report

**Files:** `scene_understanding/`, called from `pipeline/stages.py:run_site_report()`

This phase builds a georeferenced understanding of the full walk, not just the retrieved frames for a single query.

### Camera trajectory -- `scene_understanding/stella_runner.py`

`run_stella(frames_dir, output_dir, video_path?, ...)` runs StellaVSLAM inside a Docker container (`STELLA_DOCKER_IMAGE`). It produces:
- `frame_trajectory.tum` and `keyframe_trajectory.tum` -- camera poses per frame/keyframe
- `map.msg` -- full map in msgpack format

After SLAM, `_export_stella_geometry()` is called (if `STELLA_TOOLS_IMAGE` and `STELLA_PIPELINE_DIR` are set) to produce:
- `pointcloud.ply` / `pointcloud.pcd` -- coloured 3D point cloud from map landmarks
- `camera_frames_spheres.ply` -- camera position spheres for all frames
- `camera_keyframes_spheres.ply` -- camera position spheres for keyframes

If Docker is unavailable, a synthetic linear trajectory is generated as fallback. Results are cached in `trajectory.json`; set `STELLA_FORCE=1` to re-run.

Camera config is auto-selected by frame resolution: 1920-wide -> `configs/equirectangular_1920.yaml`, 3840-wide -> `configs/equirectangular_3840.yaml`. Override with `STELLA_CAMERA_YAML`.

### Walk station sampling -- `scene_understanding/trajectory_sampler.py`

`sample_trajectory(trajectory, frames_dir, n_stations)` picks `SCENE_SAMPLE_FRAMES` (default 8) evenly spaced stations from the trajectory. Each `SampledStation` carries the frame, its walk fraction (0.0-1.0), and camera xyz pose.

### Station analysis -- `scene_understanding/frame_analyzer.py`

`analyse_all_stations(stations)` sends each station frame to Gemini (concurrently) with `FRAME_ANALYSIS_PROMPT`. Gemini returns per-station structured JSON:

```json
{
  "station_id": "station_001",
  "objects_present": [...],
  "activities": [...],
  "equipment": [...],
  "materials": [...],
  "site_conditions": [...],
  "issues": [...],
  "severity": 2,
  "location": "east quadrant near hoarding",
  "bboxes": [...]
}
```

Results are written to `scene/frame_analyses.json`.

### Site synthesis -- `scene_understanding/site_synthesizer.py`

`synthesise_site_report(station_analyses)` strips `raw_text` from each station and sends the compact list to Gemini with `SITE_SYNTHESIS_PROMPT`. Gemini returns a full Markdown site report narrative. Output is written to `scene/site_synthesis.json` with fields `report_text`, `n_stations`, `coverage_fraction`, `high_severity_count`.

### Full site report stage -- `pipeline/stages.py:run_site_report()`

Orchestrates Stella -> sample -> analyse -> synthesise -> evidence crops -> HTML -> PDF in sequence under one `ProcessLogger` span tree. This is the function called by the `generate_site_report` agent tool and the `POST /api/runs/{run_id}/report` endpoint.

---

## 9. The chat agent

**Files:** `agent/`

The chat agent exposes the full pipeline through natural language via Gemini function calling.

### System instruction -- `agent/system_prompt.py`

`SITE_AGENT_SYSTEM_INSTRUCTION` is a closed-world prompt that names the 9 available tools and their routing rules:

- "Where is X?" / "Is there X?" -> `locate_object`
- "How many cranes?" -> `parse_site_query` then `count_instances`
- "How many rebars?" -> `parse_site_query` then `count_stock_units`
- "Show me water trucks" -> `retrieve_frames`
- "Generate a site report" -> `generate_site_report`

The agent is explicitly told not to invent quantities or locations.

### Tool registry -- `agent/tools.py`

`TOOL_SCHEMAS` is the list of Gemini function declarations sent in each generation call. `dispatch_tool(name, args, run_dir, plog)` routes to `_dispatch_inner()` which calls the appropriate stage function and wraps the result in `ToolResult(tool, status, message, data)`.

`answer_presence` is kept as a silent dispatch alias to `locate_object` for backward compatibility.

### Orchestrator -- `agent/orchestrator.py`

`SiteAgentOrchestrator` manages a Gemini multi-turn session with function calling enabled. The `run_turn(user_message, session_id)` method:

1. Appends the user message to conversation history
2. Calls Gemini with all tool schemas
3. If Gemini returns a function call, dispatches it, appends the function result, and loops (up to `AGENT_MAX_ITERATIONS`)
4. Returns `AgentTurnResult` with `assistant_message`, the tool that was used, and timing data

Special commands: `/reset` clears history, `help` returns a plain-text capability summary.

### Session persistence -- `agent/session.py`

Each chat session is a UUID. Turns are appended to `ai/agent_sessions/{session_id}.jsonl`. `load_session(run_dir, session_id)` reconstructs Gemini-format history for hydration. `list_sessions(run_dir)` reads all session files and returns metadata.

---

## 10. Workplan and progress assessment

**Files:** `workplan/`, `backend/routes/workplan.py`, `frontend/src/pages/Workplan.tsx`

### Workplan model -- `workplan/store.py`

A workplan is a list of milestones stored as `outputs/_project/workplan.json`:

```json
{
  "version": 1,
  "source_filename": "schedule.csv",
  "updated_at": "2026-07-30T...",
  "milestones": [
    {
      "id": "m_site_mobilisation",
      "name": "Site Mobilisation",
      "start_date": "2026-06-01",
      "end_date": "2026-06-15",
      "weeks": 2,
      "description": "...",
      "check_criteria": ["..."],
      "expected_signals": ["..."]
    }
  ]
}
```

`parse_csv(content)` reads standard project schedule CSVs (name, start, end, weeks columns).

### AI expand -- `workplan/expand.py`

`expand_milestones(plan, force)` sends each milestone's name + dates to Gemini and asks for a `description`, `check_criteria[]` (visual evidence checks), and `expected_signals[]` (what should be visible on site). With `force=false`, existing content is preserved; with `force=true` all entries are rewritten. **Dates are never modified.**

### Progress assessment -- `workplan/assess.py`

`assess_against_run(plan, run_dir)` sends the full workplan plus the run's site synthesis text and station analyses to Gemini in a single text-only call. Gemini returns per-milestone `{status, progress_pct, confidence, evidence, rationale, criteria_results}` plus top-level `overall_pct`, `summary`, `drivers[]`, `gaps[]`.

`report_is_ready(run_dir)` checks that a site report (synthesis or HTML) exists before allowing assessment.

`persist_assessment_artifacts(run_dir, assessment)` writes the assessment JSON to the run and generates progress HTML + PDF.

Progress is also written project-wide to `outputs/_project/progress/{run_id}.json` via `save_progress()`.

### UI -- `Workplan.tsx`

- Gantt-style horizontal bars, one row per milestone, proportional to date range
- Click a bar to open milestone detail panel (criteria, progress, rationale)
- CSV upload, Save, Fill with AI (expand), Rewrite all, Assess
- Progress vs site report panel using `ProgressInsights` component
- Run selector only auto-picks the first run with a report on first load; user selection persists across polls

---

## 11. Scan comparison (change analysis)

**Files:** `compare/`, `backend/routes/compare.py`, `frontend/src/components/CompareScansDrawer.tsx`

### Analysis -- `compare/analyze.py`

`run_compare(run_dir_a, run_dir_b)` first calls `order_runs()` to determine which scan is earlier (by `scan_date`, then directory mtime). Then `analyze_change(earlier, later)` builds a text-only Gemini prompt from:

- `site_synthesis.json` -> `report_text` for each run (truncated to 10 000 chars)
- Condensed station analyses (objects/equipment/materials/issues/severity) for each run

**No images are sent.** Gemini returns a structured JSON diff:

```json
{
  "summary": "2-4 sentence overall change narrative",
  "severity_delta": 1,
  "added": ["Crane has arrived on site", "..."],
  "removed": ["Excavation rubble cleared"],
  "increased_activity": ["Steel erection in progress"],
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

### Storage -- `compare/store.py`

Comparisons are stored project-wide under `outputs/_project/comparisons/`:

```
comparisons/
  index.json                           lightweight catalog
  {earlier_id}__vs__{later_id}/
    meta.json
    change_analysis.json
    change_analysis.html
    change_analysis.pdf
```

Re-running the same pair overwrites existing files and updates `created_at`.

### UI -- Dashboard -> CompareScansDrawer

A violet **Compare** tile on the Dashboard KPI strip opens a right half-screen drawer. The drawer shows:
1. Past comparisons list (click to load)
2. Two run-picker dropdowns filtered to runs with a ready site report
3. Generate button -> `POST /api/compare` -> spinner -> interactive results
4. `ChangeInsights` component renders summary, stat chips, expandable key changes, HTML/PDF download

---

## 12. Report generation

**Files:** `report/`

### Site report

`html_report.py:generate_html_report(run_result, station_analyses, ...)` builds a self-contained HTML page with station evidence cards, instance charts, and the synthesis narrative.

`pdf_report.py:generate_pdf(run_result, station_analyses, ...)` generates a ReportLab PDF, optionally embedding SAM2 masks if `USE_SAM2=true`.

### Progress report

`progress_report.py:generate_progress_html/pdf(assessment, out_path)` generates a document showing the overall percentage, drivers/gaps, and a milestone table with per-criterion verdicts.

### Change analysis report

`compare/report.py:generate_change_html/pdf(analysis, out_path)` generates documents from the change analysis payload (added/removed/increased_activity/key_changes).

### Evidence crops -- `report/evidence_crops.py`

`generate_station_evidence(station, run_dir)` crops the station frame, runs optional SAM2 segmentation on detected boxes, and writes annotated images to `evidence/{station_id}/`.

### SAM2 -- `report/sam2_helper.py`

When `USE_SAM2=true`, `segment_boxes(image, boxes)` runs SAM2 instance segmentation using the detected bounding boxes as prompts, returning per-box masks as PNG overlays. Requires `HF_TOKEN` for model download.

---

## 13. Backend API layer

**Files:** `backend/`

`backend/main.py` creates the FastAPI app, registers CORS for `localhost:5173` and `localhost:3000`, mounts all four routers, exposes `GET /api/health`, and serves the `outputs/` directory as static files at `/outputs`.

### `backend/routes/runs.py`

The main run lifecycle router. Key implementation notes:

- `list_runs()` reads every `run_*/status.json`, `result.json`, `instances.json`, `report_status.json` to build a summary list. Directories starting with `_` (e.g. `_project`) are skipped.
- `start_run()` launches `bootstrap_run()` as a background task, which only extracts frames. All analysis is triggered separately through chat or the report endpoint.
- `chat()` calls `SiteAgentOrchestrator.run_turn()` synchronously (the agent itself is already async-safe). Agent sessions are keyed by `run_id` + `session_id`.
- `stream_status()` is an SSE endpoint that polls `status.json` every second.

### `backend/routes/reports.py`

Triggers `run_site_report()` as a background task. Before starting, checks if a report is already in progress via `report_status.json`. Site report status transitions: `queued` -> `running` (each sub-stage) -> `done`.

---

## 14. Frontend

**Files:** `frontend/src/`

Built with React 18, Vite, Tailwind CSS, Recharts (charts), Lucide React (icons), React Router v6.

### `App.tsx`

Sidebar layout with nav links for Dashboard and Workplan. Routes: `/` -> Dashboard, `/workplan` -> Workplan, `/runs/:runId` -> RunDetail.

### `Dashboard.tsx`

- Four KPI tiles: Schedule progress (%), At-risk milestones, Ready scans, Compare (opens drawer)
- Compare tile is violet-styled to distinguish it as an action, not a metric
- Runs table with inline scan-date picker that PATCHes immediately
- Polls `GET /api/runs` every 5 seconds
- `CompareScansDrawer` rendered at bottom; receives current `runs[]` so no extra fetch is needed

### `RunDetail.tsx`

Five tabs: **Chat | Detection | Report | Progress | Logs**

- **Chat**: persistent session sidebar (new/switch/delete), chat input with SSE progress bar while agent is processing, message rendering with evidence thumbnails
- **Detection**: latest evidence overlay gallery (cleared on each new detect query), tracked instance cards with their best overlay, bar chart of instance counts by category
- **Report**: site report iframe embed, PDF download, Stella coverage and station info
- **Progress**: `ProgressInsights` component, progress PDF download, Assess button
- **Logs**: `process.jsonl` tail rendered as a timeline

Chat sessions are persisted to `localStorage` under key `spatialgpt.chat.session.{runId}`. A one-time migration from the old `siteai.*` key runs on mount.

### `Workplan.tsx`

See Section 10. The Gantt uses a `useMemo` computed `timeline` structure over milestones, rendered as absolutely positioned bars within a scrollable container. ResizeObserver tracks chart width.

### `ProgressInsights.tsx`

Reusable component used by both Workplan and RunDetail Progress tab. Props include `progress` (assessment), `onAssess`, `reportRuns`, `onSelectRun`. Renders overall progress bar, drivers/gaps cards, and expandable milestone rows with criteria verdict badges.

### `CompareScansDrawer.tsx` + `ChangeInsights.tsx`

`CompareScansDrawer` manages drawer open/close, fetches past comparisons, handles form state for run pickers. `ChangeInsights` is a pure display component for a `ChangeAnalysis` object: stat chips, bullet cards for added/removed/increased, expandable key-changes list with category and direction badges.

### Vite config

Proxy rules forward `/api/*` and `/outputs/*` to the FastAPI server at `:8000`. `allowedHosts` includes `*.ngrok-free.dev` so the public tunnel works without Vite rejecting the host header.

---

## 15. Run workspace on disk

Every scan creates a directory under `WORK_DIR` (default `outputs/`). The name is `run_{unix_ms}` unless overridden via CLI.

```
outputs/
+-- _project/                          project-level (above individual runs)
|   +-- workplan.json
|   +-- progress/{run_id}.json
|   +-- comparisons/
|   |   +-- index.json
|   |   \-- {cmp_id}/
|   |       +-- meta.json
|   |       +-- change_analysis.json
|   |       +-- change_analysis.html
|   |       \-- change_analysis.pdf
|   \-- logs/audit.jsonl
|
\-- run_{ms}/
    +-- run_meta.json                  input_path
    +-- status.json                    stage, percent, message, scan_date
    +-- result.json                    run summary + any instance results
    +-- frame_index.json               list of extracted frames
    +-- frames/                        JPEG keyframes
    |   \-- frame_00001.jpg ...
    +-- siglip_cache/                  SigLIP index + yaw crops
    +-- retrieved_frames.json          last SigLIP query result
    +-- raw_detections.json            flat list of Gemini boxes
    +-- detections.jsonl               same, one JSON per line
    +-- instances.json                 EDM/fallback instance list
    +-- stock_count.json               stock unit count result
    +-- presence.json                  presence coverage result
    +-- locate.json                    locate_object result
    +-- latest_evidence.json           current Detection tab content
    +-- overlays/                      bbox-annotated frames
    +-- overlays_instances/            instance-labelled frames
    +-- evidence/
    |   \-- station_001/
    |       +-- annotated.jpg
    |       \-- masks/
    +-- scene/
    |   +-- stella_output/
    |   |   +-- trajectory.json        poses keyed by frame name
    |   |   +-- frame_trajectory.tum
    |   |   +-- keyframe_trajectory.tum
    |   |   +-- map.msg
    |   |   +-- pointcloud.ply
    |   |   +-- camera_frames_spheres.ply
    |   |   \-- camera_keyframes_spheres.ply
    |   +-- frame_analyses.json        station VQA results
    |   \-- site_synthesis.json        narrative site report text
    +-- report/
    |   +-- site_report.html
    |   +-- site_report.pdf
    |   +-- progress_assessment.json
    |   +-- progress_report.html
    |   \-- progress_report.pdf
    +-- report_status.json             report progress + artifact flags
    +-- logs/
    |   \-- process.jsonl              timed tool + stage events
    \-- ai/
        \-- agent_sessions/
            \-- {uuid}.jsonl           chat turn history
```

---

## 16. Logging and audit trail

**File:** `agent/logging.py`, `workplan/audit.py`

### ProcessLogger -- per-run structured log

Every tool call and pipeline stage writes start/end events to `logs/process.jsonl`. Each line is:

```json
{
  "ts": 1785418024.1,
  "ts_iso": "2026-07-30T13:27:04Z",
  "run_id": "run_123",
  "session_id": "abc",
  "event": "stage_start|stage_end|tool_start|tool_end",
  "name": "gemini_detect",
  "status": "ok|error|degraded",
  "duration_s": 1.23,
  "meta": { "n_frames": 5, "label": "mobile_crane" }
}
```

`ctx.plog.span("name", meta={})` is a context manager that automatically writes start and end events and records duration.

### Project audit log -- `workplan/audit.py`

`log_project(event, name, ...)` appends to `outputs/_project/logs/audit.jsonl`. Used for workplan save, upload, expand, assess, and compare events. `log_run(run_id, ...)` writes to the run's `process.jsonl`. `log_both(run_id, ...)` writes to both.

---

## 17. Public access via ngrok

**File:** `scripts/start_ngrok.sh`

The script reads `NGROK_AUTHTOKEN`, `NGROK_URL`, and `NGROK_PORT` from `.env`, calls `ngrok config add-authtoken`, and starts a tunnel. If `NGROK_URL` is set, the tunnel uses that fixed subdomain; otherwise a random one is assigned.

ngrok is a **sidecar** -- it does not modify any application code or configuration. The Vite proxy continues to forward `/api` and `/outputs` to the FastAPI backend as normal; remote users hit the ngrok URL and the proxy handles the routing transparently.

The ngrok binary lives at `~/.local/bin/ngrok` (installed without sudo via the official release tarball).

---

## 18. Data shapes quick reference

### `parse_query` output
```json
{
  "target_label": "mobile_crane",
  "description": "...",
  "intent": "count | locate | presence | show | report | evidence | other",
  "counting_mode": "instance_track | stock_unit | presence | vlm_estimate",
  "retrieval_hard": false
}
```

### `RetrievalHit`
```python
RetrievalHit(frame_name, path, score, best_yaw_deg, frame_index)
```

### `ToolResult`
```python
ToolResult(tool="locate_object", status="ok|error|degraded|refused", message="...", data={})
```

### `AgentTurnResult`
```python
AgentTurnResult(
  session_id, user_message, assistant_message,
  tool_used, tool_status, tool_data,
  refused, timings, duration_s
)
```

### `instances.json`
```json
{
  "totals": { "instances": 2, "by_category": { "mobile_crane": 2 } },
  "instances": [
    {
      "instance_id": "mobile_crane_fb_001",
      "display_name": "Mobile Crane FB 001",
      "category": "mobile_crane",
      "detection_count": 3,
      "best": { "frame": "frame_00020.jpg", "bbox_xyxy": [...], "confidence": 0.99 },
      "frames": [...]
    }
  ]
}
```

### `site_synthesis.json`
```json
{
  "report_text": "## Executive Summary\n...",
  "n_stations": 8,
  "coverage_fraction": 0.95,
  "high_severity_count": 1
}
```

### `change_analysis.json`
```json
{
  "summary": "...",
  "severity_delta": 1,
  "added": ["..."],
  "removed": ["..."],
  "increased_activity": ["..."],
  "key_changes": [
    {
      "category": "equipment | materials | activities | issues | site_conditions | other",
      "title": "...",
      "detail": "...",
      "direction": "added | removed | increased | decreased | changed"
    }
  ],
  "earlier_run_id": "run_aaa",
  "later_run_id": "run_bbb",
  "earlier_scan_date": "2026-07-01",
  "later_scan_date": "2026-07-29",
  "pdf_ready": true,
  "html_ready": true
}
```

### `progress_assessment.json`
```json
{
  "run_id": "run_abc",
  "scan_date": "2026-07-29",
  "overall_pct": 42,
  "summary": "...",
  "drivers": ["..."],
  "gaps": ["..."],
  "completed_count": 4,
  "at_risk_count": 1,
  "on_track_count": 7,
  "not_observed_count": 8,
  "milestone_count": 20,
  "milestones": [
    {
      "id": "m_structural_steel",
      "name": "Structural Steel",
      "status": "in_progress",
      "progress_pct": 60,
      "confidence": 0.8,
      "evidence": ["station_003 showed steel frame erection"],
      "rationale": "...",
      "criteria_results": [
        { "criterion": "Steel columns visible", "verdict": "met", "note": "..." }
      ],
      "start_date": "2026-06-20",
      "end_date": "2026-08-15"
    }
  ]
}
```
