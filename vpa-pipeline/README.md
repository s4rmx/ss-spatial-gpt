# vpa-pipeline — self-contained Maaksons VPA (Stella → match → AI → chat)

Everything for E2E lives under this folder: source, Docker contexts, inputs, outputs.

## Layout (all under `vpa-pipeline/`)

```text
vpa-pipeline/
├── data/
│   ├── incoming/{run_id}/     # YOUR inputs: scan1.mp4, scan2.mp4, meta.json
│   └── runs/{run_id}/         # ALL outputs for that run
├── vslam/                     # Zone A Stella source (vendored; was two_scan_site/vslam)
├── packages/
│   ├── matching/              # Zone B no-DTW matching
│   ├── vpa_ai/                # Zone C tools + agent
│   └── common/                # run_id paths / status.json
├── workers/stella/run_stella.sh
├── docker/                    # Dockerfiles for stella-tools + matching + site-report
├── scripts/
│   ├── build_images.sh
│   ├── seed_incoming.sh
│   ├── run_e2e.sh
│   └── chat.sh
└── docker-compose.yml
```

## Where Stella is picked up

`run_e2e.sh` → `workers/stella/run_stella.sh` → **`vpa-pipeline/vslam/`**  
(align script: `vslam/kodifly/scripts/align_scans_via_localization.sh`)  
That script runs the image **`stella_vslam-iridescence:latest`** via `docker run`
for the SLAM binary, and **`vpa-pipeline-stella-tools:latest`** for open3d Python
export / Sim3 / final-bundle steps (not host pip).

Matching is already in-tree: `packages/matching/` → image `vpa-pipeline-matching:latest`.  
Zone C is `packages/vpa_ai/` → image `vpa-pipeline-site-report:latest`.

## Images to build (4)

| Image | Role | Build command |
|-------|------|-----------------|
| `stella_vslam-iridescence:latest` | Zone A GPU SLAM | `docker compose --profile build build stella` |
| `vpa-pipeline-stella-tools:latest` | Zone A open3d export/align | `docker compose --profile build build stella-tools` |
| `vpa-pipeline-matching:latest` | Zone B GPU VPR | `docker compose build matching` |
| `vpa-pipeline-site-report:latest` | Zone C report + chat | see below |

One-shot helper:

```bash
./scripts/build_images.sh
```

Site-report (if DNS flaky inside Docker):

```bash
./scripts/fetch_wheels.sh
docker build --network=host -f docker/Dockerfile.site-report -t vpa-pipeline-site-report:latest .
```

You already have `stella_vslam-iridescence:latest` — also need **stella-tools**, **matching**, and site-report (rebuilt by `build_images.sh`).

## From scratch (not demo)

```bash
cd /home/kodifly/Desktop/vpa-maaksons/vpa-pipeline

# 0) images once
./scripts/build_images.sh
# or just: docker compose build matching

# 1) inputs under THIS repo
./scripts/seed_incoming.sh maaksons-001
# or manually:
#   mkdir -p data/incoming/maaksons-001
#   cp /path/scan1.mp4 data/incoming/maaksons-001/scan1.mp4
#   cp /path/scan2.mp4 data/incoming/maaksons-001/scan2.mp4

# 2) full pipeline → writes data/runs/maaksons-001/
./scripts/run_e2e.sh maaksons-001

# 3) chat on that run
./scripts/chat.sh maaksons-001
```

Resume / skip:

```bash
./scripts/run_e2e.sh maaksons-001 --from-stage matching   # Stella already done
./scripts/run_e2e.sh maaksons-001 --skip-stella
FORCE_STELLA=1 ./scripts/run_e2e.sh maaksons-001           # redo Stella
```

## Demo path (artifacts already exist)

```bash
./scripts/bootstrap_demo_run.sh demo   # or existing data/runs/demo
./scripts/chat.sh demo
```

## Agent tools (unchanged)

`generate_site_report` · `query_pair` · `get_visual_evidence`  
Chat: `/pairs` `/reset` `/help` `/exit`

## Outputs

All under `data/runs/{run_id}/` (inputs copy + stella + matching JSONs + `ai/`).

## SAM2

SAM2 is always baked into `vpa-pipeline-site-report`. Toggle at inference with `USE_SAM2` in `.env` (default `true`).

```bash
docker build --network=host -f docker/Dockerfile.site-report -t vpa-pipeline-site-report:latest .
# .env: USE_SAM2=true|false  HF_TOKEN=...
```
