from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
TEXT_ENV_PATH = ROOT_DIR / ".env.text"
IMAGE_ENV_PATH = ROOT_DIR / ".env.image"
OPENAI_DEFAULT_HEADERS = {"User-Agent": "curl/8.0"}


@dataclass(frozen=True)
class OpenAIProvider:
    api_key: str
    base_url: str


@dataclass(frozen=True)
class OpenAISettings:
    api_key: str
    text_api_keys: tuple[str, ...]
    text_providers: tuple[OpenAIProvider, ...]
    image_api_keys: tuple[str, ...]
    image_providers: tuple[OpenAIProvider, ...]
    base_url: str
    image_base_url: str
    text_model: str
    image_model: str
    text_max_chars: int
    pipeline_max_beats: int
    pipeline_max_panels: int
    image_size: str
    image_max_panels: int | None
    image_prompt_max_chars: int
    image_timeout: float
    image_retries: int
    image_concurrency: int
    panel_concurrency: int
    text_timeout: float
    timeout: float


def env_value(*names: str, default: str = "") -> str:
    for name in names:
        value = os.getenv(name)
        if value:
            return value.strip()
    return default


def env_file_values_from(env_path: Path, name: str) -> list[str]:
    if not env_path.exists():
        return []

    values: list[str] = []
    pattern = re.compile(rf"^\s*{re.escape(name)}\s*=\s*(.*)\s*$")
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("#"):
            continue
        match = pattern.match(line)
        if not match:
            continue
        value = match.group(1).strip()
        if (value.startswith("'") and value.endswith("'")) or (value.startswith('"') and value.endswith('"')):
            value = value[1:-1]
        if value:
            values.append(value)
    return values


def env_file_value_from(env_path: Path, *names: str, default: str = "") -> str:
    for name in names:
        values = env_file_values_from(env_path, name)
        if values:
            return values[-1].strip()
    return default


def scoped_env_value(env_path: Path, *names: str, default: str = "") -> str:
    for name in names:
        value = os.getenv(name)
        if value:
            return value.strip()
    return env_file_value_from(env_path, *names, default=default)


def scoped_env_int(env_path: Path, *names: str, default: int) -> int:
    value = scoped_env_value(env_path, *names)
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def scoped_env_optional_int(env_path: Path, *names: str) -> int | None:
    value = scoped_env_value(env_path, *names)
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def scoped_env_float(env_path: Path, *names: str, default: float) -> float:
    value = scoped_env_value(env_path, *names)
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def parse_bool(value: str, default: bool = False) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    return default


def env_provider_pairs(env_path: Path, label: str) -> tuple[OpenAIProvider, ...]:
    keys = env_file_values_from(env_path, "API_KEY")
    urls = env_file_values_from(env_path, "BASE_URL")
    if not keys:
        return ()
    if len(keys) != len(urls):
        raise RuntimeError(f"{label} 配置错误：API_KEY 数量 {len(keys)} 与 BASE_URL 数量 {len(urls)} 不一致")
    return tuple(
        OpenAIProvider(api_key=api_key, base_url=normalize_openai_base_url(base_url))
        for api_key, base_url in zip(keys, urls)
    )


def normalize_openai_base_url(raw_url: str) -> str:
    base_url = (raw_url or "https://api.openai.com/v1").rstrip("/")
    if not re.search(r"/v\d+$", base_url):
        base_url = f"{base_url}/v1"
    return base_url


def get_openai_settings() -> OpenAISettings:
    text_providers = env_provider_pairs(TEXT_ENV_PATH, ".env.text")
    image_providers = env_provider_pairs(IMAGE_ENV_PATH, ".env.image")
    text_api_keys = tuple(provider.api_key for provider in text_providers)
    image_api_keys = tuple(provider.api_key for provider in image_providers)
    text_api_key = text_api_keys[0] if text_api_keys else ""
    text_base_url = text_providers[0].base_url if text_providers else ""
    image_base_url = image_providers[0].base_url if image_providers else ""
    return OpenAISettings(
        api_key=text_api_key,
        text_api_keys=text_api_keys,
        text_providers=text_providers,
        image_api_keys=image_api_keys,
        image_providers=image_providers,
        base_url=text_base_url,
        image_base_url=image_base_url,
        text_model=scoped_env_value(TEXT_ENV_PATH, "OPENAI_TEXT_MODEL", "LLM_MODEL", default="claude-sonnet-4-6"),
        image_model=scoped_env_value(IMAGE_ENV_PATH, "OPENAI_IMAGE_MODEL", "IMAGE_MODEL", default="gpt-image-2"),
        text_max_chars=scoped_env_int(TEXT_ENV_PATH, "OPENAI_TEXT_MAX_CHARS", "TEXT_MAX_CHARS", default=3000),
        pipeline_max_beats=scoped_env_int(TEXT_ENV_PATH, "OPENAI_PIPELINE_MAX_BEATS", "PIPELINE_MAX_BEATS", default=4),
        pipeline_max_panels=scoped_env_int(TEXT_ENV_PATH, "OPENAI_PIPELINE_MAX_PANELS", "PIPELINE_MAX_PANELS", default=18),
        image_size=scoped_env_value(IMAGE_ENV_PATH, "OPENAI_IMAGE_SIZE", "IMAGE_SIZE", default="1024x1536"),
        image_max_panels=scoped_env_optional_int(IMAGE_ENV_PATH, "OPENAI_IMAGE_MAX_PANELS", "IMAGE_GENERATION_LIMIT"),
        image_prompt_max_chars=scoped_env_int(IMAGE_ENV_PATH, "OPENAI_IMAGE_PROMPT_MAX_CHARS", default=0),
        image_timeout=scoped_env_float(IMAGE_ENV_PATH, "OPENAI_IMAGE_TIMEOUT", default=300),
        image_retries=max(0, scoped_env_int(IMAGE_ENV_PATH, "OPENAI_IMAGE_RETRIES", default=0)),
        image_concurrency=max(0, scoped_env_int(IMAGE_ENV_PATH, "OPENAI_IMAGE_CONCURRENCY", "IMAGE_CONCURRENCY", default=0)),
        panel_concurrency=max(0, scoped_env_int(TEXT_ENV_PATH, "OPENAI_PANEL_CONCURRENCY", "PANEL_CONCURRENCY", default=0)),
        text_timeout=scoped_env_float(TEXT_ENV_PATH, "OPENAI_TEXT_TIMEOUT", default=0),
        timeout=scoped_env_float(TEXT_ENV_PATH, "OPENAI_TIMEOUT", default=180),
    )
