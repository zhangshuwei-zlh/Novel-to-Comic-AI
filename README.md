# ai-comic-generator

灵漫AI 初版工程：把小说片段拆成连续漫画分镜，并按需调用图片模型生成分镜图和角色/地点资产图。

## Project Structure

- `frontend/`: Next.js 漫画工作台 UI。
- `backend/`: FastAPI 生成管线 API。
- `data/`: 本地生成结果、对话记忆、对话级资产库。
- `scripts/`: 独立调试脚本。
- `skills/`: 本地辅助技能。

## Backend

创建环境并启动服务：

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
.venv/bin/uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8001
```

后端现在只从仓库根目录的 `.env.text` 和 `.env.image` 读取模型 provider 配置，不再读取 `.env` 作为 API 配置文件。

`.env.text` 用于文本 LLM：

```bash
API_KEY=your_text_api_key
BASE_URL=https://api.openai.com/v1

OPENAI_TEXT_MODEL=gpt-5.5
OPENAI_TEXT_MAX_CHARS=3000
OPENAI_PIPELINE_MAX_BEATS=4
OPENAI_PIPELINE_MAX_PANELS=18
# 0 means no timeout for text LLM calls.
OPENAI_TEXT_TIMEOUT=0
OPENAI_TIMEOUT=180
```

`.env.image` 用于图片生成：

```bash
API_KEY=your_image_api_key
BASE_URL=https://api.openai.com/v1

OPENAI_IMAGE_MODEL=gpt-image-2
OPENAI_IMAGE_SIZE=1024x1536
OPENAI_IMAGE_PROMPT_MAX_CHARS=1800
# Optional. Leave unset to generate images for all panels; set 0 to skip image generation.
# OPENAI_IMAGE_MAX_PANELS=3
OPENAI_IMAGE_TIMEOUT=300
OPENAI_IMAGE_RETRIES=0
OPENAI_IMAGE_CONCURRENCY=0
```

多 key 配置使用重复行，`API_KEY` 和 `BASE_URL` 按出现顺序一一配对；数量必须一致。如果多个 key 使用同一个服务地址，也要重复写 `BASE_URL`：

```bash
API_KEY=text_key_1
BASE_URL=https://api.openai.com/v1
API_KEY=text_key_2
BASE_URL=https://api.openai.com/v1
```

注意：`API_KEYS`、`OPENAI_IMAGE_API_KEYS`、`OPENAI_API_KEY` 以及旧的 `.env` 文件不再作为后端 provider key 来源。

OpenAI 请求使用 `User-Agent: curl/8.0` 和 `httpx.Client(trust_env=False)`，避免本机代理环境变量影响请求。

调试接口：

```bash
curl http://127.0.0.1:8001/health
curl http://127.0.0.1:8001/api/progress/latest
curl http://127.0.0.1:8001/api/progress/<request_id>
curl http://127.0.0.1:8001/api/results
```

## Frontend

```bash
cd frontend
npm install
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8001 npm run dev -- -H 127.0.0.1 -p 3000
```

打开 `http://127.0.0.1:3000` 使用漫画工作台。

## Generated Data

本地生成数据写入 `data/`：

- `data/results/`: 生成结果 JSON。
- `data/result_assets/`: 单次结果关联图片。
- `data/conversations/`: 对话记忆。
- `data/conversation_assets/`: 对话级角色/地点资产库。
- `data/conversation_asset_images/`: 对话级资产图片。

这些目录主要用于本地开发和调试，不应提交真实生成结果或密钥文件。
