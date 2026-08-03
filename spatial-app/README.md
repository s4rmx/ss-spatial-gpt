# Spatial GPT Pipeline

End-to-end construction site intelligence with a **closed-world chat agent**:
natural language → tool call → SigLIP / Gemini / EDM / scene report.

## How to use (chat-first)

```bash
# Terminal 1 — API
uvicorn backend.main:app --reload --port 8000

# Terminal 2 — UI
cd frontend && npm run dev
# → http://localhost:5173
```

1. **Dashboard → New Run** — paste a video/frames path (optional seed query). This only extracts frames.
2. Open the run → **Chat** tab — ask questions. The agent picks a tool.
3. Inspect **Detection**, **Report**, and **Logs** tabs for artifacts and process timings.

### Example chat queries

| You say | Typical tool |
|---------|----------------|
| How many mobile cranes? | `count_instances` |
| How many rebars? | maps to `rebar_bundle` → `count_stock_units` |
| Where is the crane? / Is there scaffolding? | `locate_object` |
| Show me water trucks | `retrieve_frames` |
| Generate a site report | `generate_site_report` |

## Architecture

```
Chat message
  → SiteAgentOrchestrator (Gemini function calling)
  → one of: parse_site_query | retrieve_frames | count_* | locate_object |
            estimate_quantity | generate_site_report | get_visual_evidence
  → logs/process.jsonl + ai/agent_sessions/*.jsonl
```

### Counting modes (vocab)

Each entry in `construction_site_object_vocabulary.json` has:

- `counting_mode`: `instance_track` | `stock_unit` | `presence` | `vlm_estimate`
- `retrieval_hard`: if true, SigLIP may return `status=degraded`

### Retrieval fallbacks

1. SigLIP top-K first  
2. If max score &lt; `RETRIEVAL_SCORE_MIN` or `retrieval_hard` → **degraded** (still returns closest frames)  
3. `presence_coverage` / `locate_object` may fall back to trajectory **stations** if scene data exists  

## Logging

Per run under `outputs/{run_id}/`:

- `logs/process.jsonl` — every tool/stage start/end with `duration_s`
- `ai/agent_sessions/{session_id}.jsonl` — chat turns  
- API: `GET /api/runs/{run_id}/logs`

## CLI (batch)

```bash
python run_pipeline.py --input /path/to/video.mp4 --query "How many cranes?"
```

Uses the same counting_mode routing as chat tools.

## Key packages

| Path | Role |
|------|------|
| `agent/` | Closed-world tool agent + ProcessLogger |
| `pipeline/stages.py` | Reusable stages tools call |
| `pipeline/query_parser.py` | Vocab + intent + counting_mode |
| `backend/` | FastAPI (bootstrap, chat, logs, reports) |
| `frontend/` | Dashboard + Chat / Detection / Report / Logs |

## Env

See `.env.example`. Important new knobs:

- `AGENT_MODEL`, `AGENT_MAX_ITERATIONS`
- `RETRIEVAL_SCORE_MIN`
