from __future__ import annotations

import argparse
import base64
import os
import re
import sys
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT_DIR / "tmp" / "image-test.png"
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


def short_text(text: str, max_len: int = 300) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    if len(compact) <= max_len:
        return compact
    return compact[:max_len] + "..."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test OpenAI-compatible image generation.")
    parser.add_argument(
        "--prompt",
        default="一张竖向国漫电影感漫画分镜，雨夜咖啡馆窗边，青年角色回头看向门口，画面干净，不包含文字。",
    )
    parser.add_argument("--model", default=env_value("OPENAI_IMAGE_MODEL", "IMAGE_MODEL", default="gpt-image-2"))
    parser.add_argument("--size", default=env_value("OPENAI_IMAGE_SIZE", "IMAGE_SIZE", default="1024x1536"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--timeout", type=float, default=float(env_value("OPENAI_TIMEOUT", default="180")))
    return parser.parse_args()


def save_image_from_response(data_item: dict[str, Any], output: Path, client: httpx.Client) -> str:
    b64_json = data_item.get("b64_json")
    if isinstance(b64_json, str) and b64_json:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(base64.b64decode(b64_json))
        return f"saved base64 image to {output}"

    image_url = data_item.get("url")
    if isinstance(image_url, str) and image_url:
        image_response = client.get(image_url)
        image_response.raise_for_status()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(image_response.content)
        return f"downloaded image url to {output}"

    raise RuntimeError("image response missing b64_json or url")


def main() -> int:
    load_dotenv(ROOT_DIR / ".env")
    args = parse_args()

    api_key = env_value("OPENAI_API_KEY", "API_KEY")
    if not api_key:
        print("ERROR: missing OPENAI_API_KEY / API_KEY in .env", file=sys.stderr)
        return 2

    base_url = normalize_base_url(env_value("OPENAI_BASE_URL", "BASE_URL", default="https://api.openai.com/v1"))
    endpoint = f"{base_url}/images/generations"
    payload = {
        "model": args.model,
        "prompt": args.prompt,
        "size": args.size,
    }

    print(f"Calling image model: {args.model}")
    print(f"Endpoint: {endpoint}")
    print(f"Size: {args.size}")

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
            print(f"HTTP status: {response.status_code}")
            response.raise_for_status()
            body = response.json()
            data = body.get("data")
            if not isinstance(data, list) or not data or not isinstance(data[0], dict):
                raise RuntimeError(f"unexpected response body: {short_text(response.text)}")
            result = save_image_from_response(data[0], args.output, client)
            print(f"SUCCESS: {result}")
            return 0
    except httpx.HTTPStatusError as exc:
        print(f"ERROR: HTTP {exc.response.status_code}: {short_text(exc.response.text)}", file=sys.stderr)
    except httpx.RequestError as exc:
        print(f"ERROR: request failed: {exc}", file=sys.stderr)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
