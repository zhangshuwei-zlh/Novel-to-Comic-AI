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
# Optional: one shared pool. Text LLM uses the first key, image generation rotates all keys.
API_KEYS=key_1,key_2,key_3
# Optional: keep the text LLM on API_KEY and rotate image generation across these image-only keys.
OPENAI_IMAGE_API_KEYS=image_key_1,image_key_2,image_key_3
BASE_URL=https://api.openai.com/v1
OPENAI_IMAGE_BASE_URL=https://api.openai.com/v1
OPENAI_TEXT_MODEL=gpt-5.5
OPENAI_IMAGE_MODEL=gpt-image-2
OPENAI_TEXT_MAX_CHARS=3000
OPENAI_PIPELINE_MAX_SCENES=4
OPENAI_PIPELINE_MAX_PANELS=8
OPENAI_IMAGE_TIMEOUT=300
OPENAI_IMAGE_RETRIES=2
# 0 means no timeout for text LLM calls.
OPENAI_TEXT_TIMEOUT=0
```

`API_KEYS` is optional. If set without `API_KEY`, text LLM calls use the first key and reference-image / panel-image calls rotate across the whole pool. `OPENAI_IMAGE_API_KEYS` is also optional; if set, it overrides the shared pool for image calls only. `OPENAI_IMAGE_BASE_URL` can point image requests to a different compatible service. If `.env` contains two `API_KEY` / `BASE_URL` pairs, the backend treats the first pair as text LLM config and the second pair as image config. `OPENAI_IMAGE_MAX_PANELS` is optional. Leave it unset to generate images for every panel, set a positive number to limit generation, or set `0` to skip image generation. `OPENAI_IMAGE_TIMEOUT` controls the per-image request timeout, and `OPENAI_IMAGE_RETRIES` controls retry attempts after the first failed request.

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
