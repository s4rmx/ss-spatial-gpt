# Zone A Stella

- Source: [`../../vslam/`](../../vslam/) (vendored under `vpa-pipeline`)
- Runner: [`run_stella.sh`](run_stella.sh) — invoked by `scripts/run_e2e.sh`
- Docker images:
  - `stella_vslam-iridescence:latest` — SLAM binary (`vslam/Dockerfile.iridescence`)
  - `vpa-pipeline-stella-tools:latest` — open3d export / Sim3 (`docker/Dockerfile.stella-tools`)

```bash
# build (once)
cd ../..
docker compose --profile build build stella stella-tools

# or run only this stage against an existing prepared run:
./workers/stella/run_stella.sh ./data/runs/<run_id>
```
