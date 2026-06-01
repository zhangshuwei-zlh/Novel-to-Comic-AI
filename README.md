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
.venv/bin/uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8001
```

Environment variables:

```bash
API_KEY=your_openai_api_key
BASE_URL=https://api.openai.com/v1
OPENAI_TEXT_MODEL=gpt-5.5
OPENAI_IMAGE_MODEL=gpt-image-2
OPENAI_TEXT_MAX_CHARS=3000
OPENAI_PIPELINE_MAX_SCENES=4
OPENAI_PIPELINE_MAX_PANELS=8
OPENAI_IMAGE_TIMEOUT=300
OPENAI_IMAGE_RETRIES=2
OPENAI_TEXT_TIMEOUT=45
```

`OPENAI_IMAGE_MAX_PANELS` is optional. Leave it unset to generate images for every panel, set a positive number to limit generation, or set `0` to skip image generation. `OPENAI_IMAGE_TIMEOUT` controls the per-image request timeout, and `OPENAI_IMAGE_RETRIES` controls retry attempts after the first failed request.

OpenAI requests use `User-Agent: curl/8.0` and `httpx.Client(trust_env=False)` to avoid local proxy environment interference.

Debug progress:

```bash
curl http://127.0.0.1:8001/api/progress/latest
curl http://127.0.0.1:8001/api/progress/<request_id>
```

Frontend:

```bash
cd frontend
npm install
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8001 npm run dev -- -H 127.0.0.1 -p 3000
```
