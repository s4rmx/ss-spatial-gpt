# vpa-pipeline — running instructions

Quick reference for building images, running the full pipeline from raw scans, and chatting on an existing run **without** re-running Stella or matching.

Everything lives under:

```text
/home/kodifly/Desktop/vpa-maaksons/vpa-pipeline/
```

---

## Where to put your inputs

**Drop videos + metadata here** (one folder per project/run):

```text
vpa-pipeline/data/incoming/{run_id}/
├── scan1.mp4          # or scan1.MP4 / .mov
├── scan2.mp4
└── meta.json          # run_id + frame_skip only (see below)
```

**Example template** (copy and edit):

```text
vpa-pipeline/data/incoming/_example/meta.json
```

`meta.json` is **not** auto-extracted from the video files. Only these fields are used:

| Field | Used by |
|-------|---------|
| `run_id` | Identity (should match folder name); set by `seed_incoming.sh` |
| `frame_skip` | Zone A Stella (default `15`) |

Everything else (`TARGET_SITE_PAIRS`, `USE_SAM2`, `CONF_PAIR_MIN`, `PROJECT_NAME`, scan labels, Gemini keys, …) comes from **`vpa-pipeline/.env`**.

**Helper to seed from existing site videos:**

```bash
./scripts/seed_incoming.sh maaksons-001
# copies ../two_scan_site/scan1.MP4 + scan2.MP4 and a templated meta.json
```

Or manually:

```bash
mkdir -p data/incoming/maaksons-001
cp /path/to/scan1.MP4 data/incoming/maaksons-001/scan1.mp4
cp /path/to/scan2.MP4 data/incoming/maaksons-001/scan2.mp4
cp data/incoming/_example/meta.json data/incoming/maaksons-001/meta.json
# edit meta.json — set run_id + frame_skip only; other knobs live in .env
```

---

## Where outputs go

After E2E, **all artifacts for that run** are under:

```text
vpa-pipeline/data/runs/{run_id}/
├── inputs/                    # copy of incoming videos + meta
├── stella/scan1_final/        # Zone A
├── step3_aligned_pairs.json   # Zone B
├── figures/
├── ai/                        # Zone C (reports, VQA, evidence, chat sessions)
├── logs/                      # process.log + process.jsonl (E2E + chat timings)
└── status.json                # stage progress
```

Chat and tools read/write this folder. You do **not** need to re-run the pipeline to chat again.

**Process timings** (wall-clock per E2E stage and each chat turn/step):

```bash
tail -f data/runs/$RUN_ID/logs/process.log
```

Structured twin: `data/runs/$RUN_ID/logs/process.jsonl`. Existing `status.json` / `ai/agent_sessions` / query logs are unchanged.

**Matched-pair stations** (one grey sphere per confident pair on the aligned cloud):

- `step3_aligned_pairs_enriched.json` includes `pose_station_xyz` (midpoint of scan1/scan2 camera centers in the Stella viewer frame)
- `figures/matched_pair_station_trajectory.ply` — sparse walk-order trajectory for CloudCompare

Regenerate after matching (no full pipeline):

```bash
./scripts/run_e2e.sh maaksons-001 --from-stage enrich --skip-report
docker compose run --rm --entrypoint python matching -m matching.export_pair_stations --run-dir /data/runs/maaksons-001
```

CloudCompare overlay: load `stella/scan1_final/aligned/run2_pointcloud.ply` plus `figures/matched_pair_station_trajectory.ply` (same coordinate frame).

**Site report PDF** (self-contained, masks baked at 75% opacity):

```bash
PYTHONPATH=packages/common:packages/vpa_ai python -m vpa_ai \
  --output-root data/runs/$RUN_ID --site-root data/runs/$RUN_ID \
  export-pdf --mask-opacity 0.75
# -> data/runs/$RUN_ID/ai/site_change_report.pdf
```

Also written automatically at the end of `site-report` when reportlab is installed.

---

## What each zone is

| Zone | What it does | Code / image |
|------|----------------|--------------|
| **A — Stella** | SLAM both scans, align scan1 → scan2, export `scan1_final` | `vslam/` + `stella_vslam-iridescence` + `vpa-pipeline-stella-tools` |
| **B — Matching** | DINOv2 VPR, no-DTW pairs, SSIM stats | `packages/matching/` + image `vpa-pipeline-matching:latest` |
| **C — AI** | Enrich pairs, Gemini report/HTML/evidence, agent chat | `packages/vpa_ai/` + image `vpa-pipeline-site-report:latest` |

Orchestrator: `scripts/run_e2e.sh` runs A → B → enrich → site-report in order.

---

## Docker images you need (4)

| Image | Zone | Purpose | Build |
|-------|------|---------|--------|
| `stella_vslam-iridescence:latest` | A | GPU SLAM binary | `docker compose --profile build build stella` |
| `vpa-pipeline-stella-tools:latest` | A | open3d export / Sim3 / final PLY | `docker compose --profile build build stella-tools` |
| `vpa-pipeline-matching:latest` | B | GPU VPR matching | `docker compose build matching` |
| `vpa-pipeline-site-report:latest` | C | Report + chat + 3 tools | see below |

**Build all (recommended once):**

```bash
cd ~/Desktop/vpa-maaksons/vpa-pipeline
./scripts/build_images.sh
```

Site-report only (if you already fetched wheels):

```bash
./scripts/fetch_wheels.sh   # if Docker build can't reach PyPI
docker build --network=host -f docker/Dockerfile.site-report -t vpa-pipeline-site-report:latest .
```

**Prereqs:** Docker, NVIDIA Container Toolkit (Zones A & B), `.env` with `GEMINI_API_KEY` (Zone C).

---

## From scratch (full pipeline)

```bash
cd ~/Desktop/vpa-maaksons/vpa-pipeline

# 0) Config
cp .env.example .env    # add GEMINI_API_KEY, optional USE_SAM2 / HF_TOKEN

# 1) Images (once)
./scripts/build_images.sh
# or at minimum: docker compose build matching

# 2) Inputs → data/incoming/{run_id}/
./scripts/seed_incoming.sh maaksons-001
# edit data/incoming/maaksons-001/meta.json frame_skip if needed; Zone C knobs in .env

# 3) Full E2E → data/runs/maaksons-001/
./scripts/run_e2e.sh maaksons-001

# 4) Chat on that project (no pipeline rerun)
./scripts/chat.sh maaksons-001
```

**Resume / partial runs:**

```bash
./scripts/run_e2e.sh maaksons-001 --from-stage matching    # Stella already done
./scripts/run_e2e.sh maaksons-001 --skip-stella
./scripts/run_e2e.sh maaksons-001 --skip-report             # matching + enrich only
FORCE_STELLA=1 ./scripts/run_e2e.sh maaksons-001            # redo Zone A
```

---

## Chat-only on an existing run

If `data/runs/{run_id}/` already has matching outputs (and ideally `ai/` from a prior report):

```bash
./scripts/chat.sh maaksons-001
```

This starts the agent REPL with all three tools. It mounts `data/runs/maaksons-001` — **no Stella or matching rerun**.

| Tool | Needs |
|------|--------|
| `generate_site_report` | `step3_aligned_pairs.json` (+ Stella bundle); calls Gemini again |
| `query_pair` | `pair_id` + question |
| `get_visual_evidence` | `pair_id`; uses cache or generates evidence on demand |

**In-chat commands:** `/pairs` `/reset` `/help` `/exit`

Session logs: `data/runs/{run_id}/ai/agent_sessions/*.jsonl`  
Process timings: `data/runs/{run_id}/logs/process.log` (also written during `run_e2e.sh`)

---

## Demo path (reuse old notebook outputs)

Only for testing Zone C without re-running A/B:

```bash
./scripts/bootstrap_demo_run.sh demo
./scripts/chat.sh demo
```

This links/copies from `two_scan_site/outputs-no-dtw`. **Not** the from-scratch path.

---

## Agent interface (unchanged from py-package)

Closed-world tools only:

1. `generate_site_report`
2. `query_pair` (`pair_id` + `question`)
3. `get_visual_evidence` (hybrid: cache if present, else on-demand VQA + evidence)

---

## SAM2

SAM2 is **always installed** in `vpa-pipeline-site-report`. Runtime toggle via `.env`:

```bash
USE_SAM2=true    # default — masks on Gemini bboxes
USE_SAM2=false   # Gemini bboxes / crops only (skip mask forward pass)
HF_TOKEN=...     # needed to download SAM2 weights first time
```

Rebuild Zone C (SAM2 always baked):

```bash
docker build --network=host -f docker/Dockerfile.site-report -t vpa-pipeline-site-report:latest .
# or: ./scripts/build_images.sh
```

---

## Troubleshooting

| Issue | Check |
|-------|--------|
| Stella fails | `docker images \| grep stella`; GPU + `vslam/vocab/orb_vocab.fbow` |
| Matching fails | `docker compose build matching`; GPU in compose |
| Chat can't find pairs | `data/runs/{id}/step3_aligned_pairs.json` exists |
| `/pairs` empty | run `enrich` or full E2E first |
| Docker build DNS errors | `./scripts/fetch_wheels.sh` then `docker build --network=host ...` |

For architecture and Cloud Run notes, see [README.md](README.md).
