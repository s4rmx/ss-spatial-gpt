# vpa-ai (Zone C)

Ported from `two_scan_site/py-package`. Install inside `vpa-pipeline`:

```bash
pip install -e packages/vpa_ai
export VPA_OUTPUT_ROOT=/path/to/data/runs/{run_id}
export VPA_MATCHING_UTILS=/path/to/packages/matching
vpa-ai chat --output-root "$VPA_OUTPUT_ROOT"
```

See [../../README.md](../../README.md) for Docker E2E usage.

## Agent tools (closed world)

| Tool | Purpose |
|------|---------|
| `generate_site_report` | Full MD + HTML + evidence |
| `query_pair` | Targeted Q&A (`pair_id` + `question`) |
| `get_visual_evidence` | Hybrid cache / on-demand bbox+mask payload |

Chat commands: `/pairs` `/reset` `/help` `/exit`
