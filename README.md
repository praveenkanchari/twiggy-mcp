# Twiggy MCP Project (Repaired)

Persistent, authenticated, guardrail-enforced food ordering platform using FastAPI, SQLite, Official Python MCP SDK (Streamable HTTP), and Google Gemini (`google-genai`) with deterministic fallback.

## Datasets Preserved
- `data/restaurants.json`: 120 restaurants
- `data/dishes.json`: 3,000 dishes
- `data/sample_intents.json`: 40 sample intents

## Quick Start
```bash
cp .env.example .env
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

## Testing & Evaluations
```bash
python -m unittest discover -s backend/tests -v
python -m evals.run_evals
```
