# ai-comic-generator

灵漫AI 初版工程。

## Structure

- `frontend/`: Next.js comic studio UI.
- `backend/`: FastAPI pipeline API.
- `skills/`: local helper skills.

## Local Development

Backend:

```bash
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
.venv/bin/uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

Frontend:

```bash
cd frontend
npm install
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000 npm run dev -- -H 127.0.0.1 -p 3000
```
