# Place scan1.mp4 and scan2.mp4 next to meta.json, then:
#   ./scripts/prepare_run.sh <run_id>
# after renaming this folder to your run_id under data/incoming/
#
# meta.json fields (only these are used):
#   run_id     — must match the folder name
#   frame_skip — Stella SLAM sampling (Zone A); default 15
#
# Report labels, TARGET_SITE_PAIRS, USE_SAM2, CONF_PAIR_MIN, etc.
# come from vpa-pipeline/.env — not from this file.
