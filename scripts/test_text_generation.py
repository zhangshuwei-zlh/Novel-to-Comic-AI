from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Literal

import httpx
from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_HEADERS = {"User-Agent": "curl/8.0"}


def env_value(*names: str, default: str = "") -> str:
    for name in names:
        value = os.getenv(name)
        if value:
            return value.strip()
    return default


def normalize_base_url(raw_url: str) -> str:
    base_url = (raw_url or "https://api.openai.com/v1").rstrip("/")
    if not re.search(r"/v\d+$", base_url):
        base_url = f"{base_url}/v1"
    return base_url


def short_text(text: str, max_len: int = 600) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= max_len:
        return compact
    return compact[:max_len] + "..."


def extract_response_text(payload: dict[str, Any]) -> str:
    output_text = payload.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    chunks: list[str] = []
    output = payload.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if isinstance(content, str):
                chunks.append(content)
            if not isinstance(content, list):
                continue
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    chunks.append(part["text"])
    return "\n".join(chunks).strip()


def extract_chat_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    message = first.get("message")
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    return content.strip() if isinstance(content, str) else ""


def make_payload(api: Literal["responses", "chat"], model: str, prompt: str) -> tuple[str, dict[str, Any]]:
    if api == "responses":
        return (
            "responses",
            {
                "model": model,
                "input": [
                    {"role": "system", "content": "你只输出严格 JSON。"},
                    {"role": "user", "content": prompt},
                ],
                "text": {"format": {"type": "json_object"}},
            },
        )
    return (
        "chat/completions",
        {
            "model": model,
            "messages": [
                {"role": "system", "content": "你只输出严格 JSON。"},
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test OpenAI-compatible text generation.")
    parser.add_argument("--api", choices=["responses", "chat"], default="chat")
    parser.add_argument("--model", default=env_value("OPENAI_TEXT_MODEL", "LLM_MODEL", default="gpt-5.5"))
    parser.add_argument("--timeout", type=float, default=45)
    parser.add_argument(
        "--prompt",
        default='请返回 {"ok": true, "summary": "文本模型连通"}，不要输出其它内容。',
    )
    return parser.parse_args()


def main() -> int:
    load_dotenv(ROOT_DIR / ".env")
    args = parse_args()

    api_key = env_value("OPENAI_API_KEY", "API_KEY")
    if not api_key:
        print("ERROR: missing OPENAI_API_KEY / API_KEY in .env", file=sys.stderr, flush=True)
        return 2

    base_url = normalize_base_url(env_value("OPENAI_BASE_URL", "BASE_URL", default="https://api.openai.com/v1"))
    path, payload = make_payload(args.api, args.model, args.prompt)
    endpoint = f"{base_url}/{path}"

    print(f"Calling text model: {args.model}", flush=True)
    print(f"API: {args.api}", flush=True)
    print(f"Endpoint: {endpoint}", flush=True)
    print(f"Timeout: {args.timeout}s", flush=True)

    try:
        with httpx.Client(trust_env=False, timeout=args.timeout, headers=DEFAULT_HEADERS) as client:
            response = client.post(
                endpoint,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            print(f"HTTP status: {response.status_code}", flush=True)
            response.raise_for_status()
            body = response.json()
            text = extract_response_text(body) if args.api == "responses" else extract_chat_text(body)
            print("Response text:", flush=True)
            print(short_text(text or json.dumps(body, ensure_ascii=False)), flush=True)
            return 0
    except httpx.HTTPStatusError as exc:
        print(f"ERROR: HTTP {exc.response.status_code}: {short_text(exc.response.text)}", file=sys.stderr, flush=True)
    except httpx.RequestError as exc:
        print(f"ERROR: request failed: {exc}", file=sys.stderr, flush=True)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
