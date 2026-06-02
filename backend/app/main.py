from __future__ import annotations

import html
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Literal
from uuid import uuid4
from urllib.parse import quote

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

from .asset_registry import apply_asset_refs_to_panels, build_scene_asset_snapshots
from .image_service import ensure_panel_reference_images, generate_panel_image
from .preprocessing import preprocess_text
from .result_store import RESULT_ASSETS_DIR, delete_saved_result, list_saved_results, load_result_from_disk, save_result_to_disk
from .schemas import (
    CharacterAsset,
    ComicPage,
    DisplayText,
    GenerateRequest,
    GenerateResponse,
    JobProgress,
    LocationAsset,
    PanelUnit,
    PipelineStep,
    ResultSummary,
    SceneAssetSnapshot,
    SceneUnit,
)


ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")

OPENAI_DEFAULT_HEADERS = {"User-Agent": "curl/8.0"}
MAX_PROGRESS_RECORDS = 30

PROGRESS_LOCK = Lock()
PROGRESS_BY_ID: dict[str, dict[str, Any]] = {}
LATEST_REQUEST_ID: str | None = None
RESULT_LOCK = Lock()
RESULT_BY_ID: dict[str, GenerateResponse] = {}

STAGE_NAMES = {
    "received": "收到请求",
    "clean_text": "文本清洗",
    "resolve_mentions": "模糊指代处理",
    "llm_pipeline": "LLM结构化解析",
    "llm_resolve": "LLM指代消解",
    "llm_assets": "LLM基础资产识别",
    "llm_scenes": "LLM场景分解",
    "llm_panels": "LLM分镜拆解",
    "parse_llm_payload": "结构化结果解析",
    "asset_snapshots": "场景资产快照",
    "asset_reference_images": "按需参考图生成",
    "local_fallback": "本地规则回退",
    "image_generation": "分镜图片生成",
    "paginate": "漫画分页",
    "completed": "生成完成",
    "failed": "生成失败",
}

app = FastAPI(title="Lingman AI Pipeline", version="0.1.0")
app.mount("/api/result-assets", StaticFiles(directory=RESULT_ASSETS_DIR, check_dir=False), name="result-assets")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:3000",
        "http://localhost:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@dataclass(frozen=True)
class OpenAISettings:
    api_key: str
    image_api_keys: tuple[str, ...]
    base_url: str
    image_base_url: str
    text_model: str
    image_model: str
    text_max_chars: int
    pipeline_max_scenes: int
    pipeline_max_panels: int
    image_size: str
    image_max_panels: int | None
    image_prompt_max_chars: int
    image_timeout: float
    image_retries: int
    text_timeout: float
    timeout: float


def env_value(*names: str, default: str = "") -> str:
    for name in names:
        value = os.getenv(name)
        if value:
            return value.strip()
    return default


def env_list(*names: str) -> tuple[str, ...]:
    raw = env_value(*names)
    if not raw:
        return ()
    parts = re.split(r"[\n,;]+", raw)
    return tuple(part.strip() for part in parts if part.strip())


def env_file_values(name: str) -> list[str]:
    env_path = ROOT_DIR / ".env"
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


def env_int(*names: str, default: int) -> int:
    value = env_value(*names)
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def env_optional_int(*names: str) -> int | None:
    value = env_value(*names)
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def env_float(*names: str, default: float) -> float:
    value = env_value(*names)
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def normalize_openai_base_url(raw_url: str) -> str:
    base_url = (raw_url or "https://api.openai.com/v1").rstrip("/")
    if not re.search(r"/v\d+$", base_url):
        base_url = f"{base_url}/v1"
    return base_url


def get_openai_settings() -> OpenAISettings:
    file_api_keys = env_file_values("API_KEY")
    file_base_urls = env_file_values("BASE_URL")
    shared_api_keys = env_list("OPENAI_API_KEYS", "API_KEYS")
    text_api_key = env_value("OPENAI_API_KEY") or (shared_api_keys[0] if shared_api_keys else "")
    if not text_api_key and file_api_keys:
        text_api_key = file_api_keys[0]
    if not text_api_key:
        text_api_key = env_value("API_KEY")
    if not text_api_key and shared_api_keys:
        text_api_key = shared_api_keys[0]
    image_api_keys = env_list("OPENAI_IMAGE_API_KEYS", "IMAGE_API_KEYS")
    single_image_key = env_value("OPENAI_IMAGE_API_KEY", "IMAGE_API_KEY")
    if not single_image_key and len(file_api_keys) >= 2:
        single_image_key = file_api_keys[1]
    if not image_api_keys and single_image_key:
        image_api_keys = (single_image_key,)
    if not image_api_keys and shared_api_keys:
        image_api_keys = shared_api_keys
    if not image_api_keys and text_api_key:
        image_api_keys = (text_api_key,)
    text_base_url = env_value("OPENAI_BASE_URL")
    if not text_base_url and file_base_urls:
        text_base_url = file_base_urls[0]
    if not text_base_url:
        text_base_url = env_value("BASE_URL", default="https://api.openai.com/v1")
    image_base_url = env_value("OPENAI_IMAGE_BASE_URL", "IMAGE_BASE_URL")
    if not image_base_url and len(file_base_urls) >= 2:
        image_base_url = file_base_urls[1]
    if not image_base_url:
        image_base_url = text_base_url
    return OpenAISettings(
        api_key=text_api_key,
        image_api_keys=image_api_keys,
        base_url=normalize_openai_base_url(text_base_url),
        image_base_url=normalize_openai_base_url(image_base_url),
        text_model=env_value("OPENAI_TEXT_MODEL", "LLM_MODEL", default="gpt-5.5"),
        image_model=env_value("OPENAI_IMAGE_MODEL", "IMAGE_MODEL", default="gpt-image-2"),
        text_max_chars=env_int("OPENAI_TEXT_MAX_CHARS", "TEXT_MAX_CHARS", default=3000),
        pipeline_max_scenes=env_int("OPENAI_PIPELINE_MAX_SCENES", "PIPELINE_MAX_SCENES", default=4),
        pipeline_max_panels=env_int("OPENAI_PIPELINE_MAX_PANELS", "PIPELINE_MAX_PANELS", default=8),
        image_size=env_value("OPENAI_IMAGE_SIZE", "IMAGE_SIZE", default="1024x1536"),
        image_max_panels=env_optional_int("OPENAI_IMAGE_MAX_PANELS", "IMAGE_GENERATION_LIMIT"),
        image_prompt_max_chars=env_int("OPENAI_IMAGE_PROMPT_MAX_CHARS", default=1800),
        image_timeout=env_float("OPENAI_IMAGE_TIMEOUT", default=300),
        image_retries=max(0, env_int("OPENAI_IMAGE_RETRIES", default=2)),
        text_timeout=env_float("OPENAI_TEXT_TIMEOUT", default=0),
        timeout=env_float("OPENAI_TIMEOUT", default=180),
    )


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def progress_response(record: dict[str, Any]) -> JobProgress:
    started_at: datetime = record["started_at"]
    updated_at: datetime = record["updated_at"]
    finished_at: datetime | None = record.get("finished_at")
    elapsed_to = finished_at or updated_at
    return JobProgress(
        request_id=record["request_id"],
        status=record["status"],
        stage_key=record["stage_key"],
        stage_name=record["stage_name"],
        detail=record["detail"],
        started_at=started_at.isoformat(),
        updated_at=updated_at.isoformat(),
        finished_at=finished_at.isoformat() if finished_at else None,
        elapsed_seconds=round((elapsed_to - started_at).total_seconds(), 1),
    )


def prune_progress_locked() -> None:
    if len(PROGRESS_BY_ID) <= MAX_PROGRESS_RECORDS:
        return
    sorted_ids = sorted(PROGRESS_BY_ID, key=lambda key: PROGRESS_BY_ID[key]["started_at"])
    for request_id in sorted_ids[: len(PROGRESS_BY_ID) - MAX_PROGRESS_RECORDS]:
        PROGRESS_BY_ID.pop(request_id, None)


def set_progress(
    request_id: str,
    stage_key: str,
    detail: str,
    status: Literal["running", "done", "failed"] = "running",
) -> JobProgress:
    global LATEST_REQUEST_ID

    now = utc_now()
    stage_name = STAGE_NAMES.get(stage_key, stage_key)
    with PROGRESS_LOCK:
        existing = PROGRESS_BY_ID.get(request_id)
        started_at = existing["started_at"] if existing else now
        record = {
            "request_id": request_id,
            "status": status,
            "stage_key": stage_key,
            "stage_name": stage_name,
            "detail": detail,
            "started_at": started_at,
            "updated_at": now,
            "finished_at": now if status in {"done", "failed"} else None,
        }
        PROGRESS_BY_ID[request_id] = record
        LATEST_REQUEST_ID = request_id
        prune_progress_locked()

    progress = progress_response(record)
    print(f"[progress] {request_id} {status} {stage_key} - {detail}", flush=True)
    return progress


def get_progress(request_id: str) -> JobProgress | None:
    with PROGRESS_LOCK:
        record = PROGRESS_BY_ID.get(request_id)
        if not record:
            return None
        return progress_response(record)


def get_latest_progress() -> JobProgress | None:
    with PROGRESS_LOCK:
        if not LATEST_REQUEST_ID:
            return None
        record = PROGRESS_BY_ID.get(LATEST_REQUEST_ID)
        if not record:
            return None
        return progress_response(record)


def set_result(request_id: str, result: GenerateResponse) -> None:
    with RESULT_LOCK:
        RESULT_BY_ID[request_id] = result
    save_result_to_disk(result)


def get_result(request_id: str) -> GenerateResponse | None:
    with RESULT_LOCK:
        result = RESULT_BY_ID.get(request_id)
    if result:
        return result
    result = load_result_from_disk(request_id)
    if result:
        with RESULT_LOCK:
            RESULT_BY_ID[request_id] = result
    return result


def delete_result(request_id: str) -> bool:
    with RESULT_LOCK:
        memory_deleted = RESULT_BY_ID.pop(request_id, None) is not None
    disk_deleted = delete_saved_result(request_id)
    return memory_deleted or disk_deleted


LOCATION_WORDS = (
    "房间",
    "卧室",
    "客厅",
    "街道",
    "巷子",
    "教室",
    "学校",
    "医院",
    "咖啡馆",
    "森林",
    "宫殿",
    "办公室",
    "车站",
    "门口",
    "走廊",
)

ACTION_WORDS = (
    "穿着",
    "穿",
    "说",
    "问",
    "喊",
    "看",
    "看着",
    "走",
    "站",
    "坐",
    "来到",
    "笑",
    "皱眉",
    "回头",
    "抬头",
    "低声",
    "沉默",
    "伸手",
    "推开",
    "握紧",
)

SPEECH_VERBS = ("说", "问", "喊", "低声说", "轻声说", "冷冷说", "笑着说", "皱眉说")
TEXT_TYPES = {"dialogue", "monologue", "narration", "emotion", "sfx"}
INVALID_CHARACTER_NAME_PARTS = ("穿着", "外套", "连衣裙", "校服", "衬衫", "长裙", "西装", "风衣", "斗篷", "睡衣")


def split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    current: list[str] = []
    ending = "。！？!?；;"
    quote_chars = "”\""
    index = 0
    while index < len(text):
        char = text[index]
        current.append(char)
        if char in ending:
            if index + 1 < len(text) and text[index + 1] in quote_chars:
                index += 1
                current.append(text[index])
            sentence = "".join(current).strip()
            if sentence:
                sentences.append(sentence)
            current = []
        index += 1
    tail = "".join(current).strip()
    if tail:
        sentences.append(tail)
    return sentences


def short_text(text: str, max_len: int = 48) -> str:
    compact = re.sub(r"\s+", "", text)
    if len(compact) <= max_len:
        return compact
    return compact[:max_len] + "..."


def extract_characters(text: str) -> list[CharacterAsset]:
    names: list[str] = []
    pattern = rf"([\u4e00-\u9fff]{{2,4}})(?:{'|'.join(ACTION_WORDS)})"
    for match in re.finditer(pattern, text):
        name = normalize_character_name(match.group(1))
        if name not in names and not any(word in name for word in LOCATION_WORDS + INVALID_CHARACTER_NAME_PARTS):
            names.append(name)
    for speaker in re.findall(r"([\u4e00-\u9fff]{2,4})(?:说|问|喊)?[：:「\"]", text):
        normalized = normalize_character_name(speaker)
        if normalized and normalized not in names and not any(word in normalized for word in INVALID_CHARACTER_NAME_PARTS):
            names.append(normalized)
    if not names:
        names = ["主角"]
    return [
        CharacterAsset(
            character_id=f"C{index:03d}",
            name=name,
            role_type="主要角色" if index == 1 else "剧情角色",
            appearance="基础外观待生成定妆图确认",
            state="沿用角色基础设定，随分镜更新表情与动作",
        )
        for index, name in enumerate(names[:8], start=1)
    ]


def extract_locations(text: str) -> list[LocationAsset]:
    found: list[str] = []
    for word in LOCATION_WORDS:
        if word in text and word not in found:
            found.append(word)
    if not found:
        found = ["未明确地点"]
    return [
        LocationAsset(
            location_id=f"L{index:03d}",
            name=name,
            visual_anchor="保持空间布局、主色调和核心道具一致",
            mutable_factors=["时间", "光线", "天气", "镜头角度", "临时道具"],
        )
        for index, name in enumerate(found[:6], start=1)
    ]


def split_scenes(text: str) -> list[SceneUnit]:
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    if not paragraphs:
        paragraphs = [text]

    scenes: list[str] = []
    current: list[str] = []
    for paragraph in paragraphs:
        transition = any(keyword in paragraph for keyword in ["第二天", "次日", "夜里", "清晨", "来到", "进入", "离开"])
        if transition and current:
            scenes.append("\n".join(current))
            current = []
        current.append(paragraph)
        if transition or len("".join(current)) > 320:
            scenes.append("\n".join(current))
            current = []
    if current:
        scenes.append("\n".join(current))

    return [
        SceneUnit(scene_id=f"S{index:03d}", scene_text=scene, summary=short_text(scene, 42))
        for index, scene in enumerate(scenes[:8], start=1)
    ]


def classify_panel(sentence: str) -> tuple[str, str]:
    if "“" in sentence or "\"" in sentence or "：" in sentence or ":" in sentence:
        return "对白推进", "中景"
    if any(word in sentence for word in ["砰", "轰", "啪", "冲", "跑", "推开"]):
        return "动作推进", "动态镜头"
    if any(word in sentence for word in ["看见", "发现", "手中", "眼神"]):
        return "信息线索", "特写"
    if any(word in sentence for word in LOCATION_WORDS):
        return "环境交代", "远景"
    return "情绪反应", "近景"


def normalize_character_name(name: str) -> str:
    normalized = name.strip(" ：:“”\"")
    for verb in sorted(SPEECH_VERBS + ACTION_WORDS, key=len, reverse=True):
        if normalized.endswith(verb):
            normalized = normalized[: -len(verb)]
    return normalized


def extract_display_text(sentence: str) -> list[DisplayText]:
    texts: list[DisplayText] = []
    for speaker, speech in re.findall(r"([\u4e00-\u9fff]{2,4})(?:说|问|喊)?[：:][“\"]?([^”\"\n]+)", sentence):
        normalized_speaker = normalize_character_name(speaker)
        texts.append(
            DisplayText(
                text=speech.strip(),
                text_type="dialogue",
                speaker=normalized_speaker,
                placement_hint="对话气泡",
            )
        )
    for quote_text in re.findall(r"[“\"]([^”\"]+)[”\"]", sentence):
        if not any(item.text == quote_text for item in texts):
            texts.append(
                DisplayText(
                    text=quote_text.strip(),
                    text_type="dialogue",
                    placement_hint="对话气泡",
                )
            )
    for sfx in re.findall(r"(砰|轰|啪|咔哒|哗啦)", sentence):
        texts.append(DisplayText(text=sfx, text_type="sfx", placement_hint="音效字"))
    return texts[:3]


def select_panel_sentences(sentences: list[str], limit: int = 8) -> list[str]:
    selected: list[str] = []

    def add(sentence: str) -> None:
        if sentence and sentence not in selected and len(selected) < limit:
            selected.append(sentence)

    for sentence in sentences[:2]:
        add(sentence)
    for sentence in sentences:
        if extract_display_text(sentence):
            add(sentence)
    for sentence in sentences:
        if any(word in sentence for word in ["推开", "看见", "发现", "拿出", "递", "冲", "跑", "亮起", "熄灭"]):
            add(sentence)
    for sentence in sentences:
        add(sentence)
    return selected


def svg_data_url(index: int, title: str, style: str, panel_type: str, shot_type: str) -> str:
    colors = [
        ("#f6d365", "#6a5acd"),
        ("#9be7c3", "#243b55"),
        ("#f7b2ad", "#184e77"),
        ("#b8c6ff", "#2f4858"),
        ("#ffd166", "#355070"),
    ]
    start, end = colors[(index - 1) % len(colors)]
    safe_title = html.escape(short_text(title, 18))
    safe_style = html.escape(style)
    safe_meta = html.escape(f"{panel_type} / {shot_type}")
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="810" height="1074" viewBox="0 0 810 1074">
<defs>
<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
<stop offset="0%" stop-color="{start}"/>
<stop offset="100%" stop-color="{end}"/>
</linearGradient>
</defs>
<rect width="810" height="1074" fill="url(#bg)"/>
<rect x="54" y="64" width="702" height="946" rx="28" fill="rgba(255,255,255,0.18)" stroke="rgba(255,255,255,0.55)" stroke-width="3"/>
<circle cx="620" cy="238" r="82" fill="rgba(255,255,255,0.26)"/>
<path d="M128 738 C242 560 365 612 448 470 C532 328 620 382 694 284" fill="none" stroke="rgba(255,255,255,0.58)" stroke-width="24" stroke-linecap="round"/>
<rect x="104" y="804" width="602" height="118" rx="24" fill="rgba(13,18,31,0.62)"/>
<text x="122" y="858" fill="#fff" font-size="34" font-family="Arial, sans-serif">{safe_title}</text>
<text x="122" y="902" fill="rgba(255,255,255,0.78)" font-size="24" font-family="Arial, sans-serif">{safe_meta}</text>
<text x="104" y="148" fill="rgba(255,255,255,0.9)" font-size="28" font-family="Arial, sans-serif">{safe_style}</text>
<text x="104" y="206" fill="rgba(255,255,255,0.86)" font-size="64" font-weight="700" font-family="Arial, sans-serif">P{index:03d}</text>
</svg>"""
    return "data:image/svg+xml;charset=utf-8," + quote(svg)


def build_panels(
    scenes: list[SceneUnit],
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
    style: str,
) -> list[PanelUnit]:
    panels: list[PanelUnit] = []
    known_names = [character.name for character in characters]
    default_location = locations[0].name if locations else "未明确地点"

    for scene in scenes:
        sentences = split_sentences(scene.scene_text)
        if not sentences:
            sentences = [scene.scene_text]
        for sentence in select_panel_sentences(sentences):
            panel_index = len(panels) + 1
            panel_type, shot_type = classify_panel(sentence)
            visible_characters = [name for name in known_names if name in sentence] or known_names[:1]
            location = next((loc.name for loc in locations if loc.name in sentence), default_location)
            prompt = (
                f"{style}，{shot_type}，{panel_type}，画面表现：{short_text(sentence, 72)}；"
                f"角色：{'、'.join(visible_characters)}；地点：{location}；保持连续漫画角色与场景一致。"
            )
            panels.append(
                PanelUnit(
                    panel_id=f"P{panel_index:03d}",
                    scene_id=scene.scene_id,
                    panel_type=panel_type,
                    shot_type=shot_type,
                    plot_content=short_text(sentence, 72),
                    original_text=sentence,
                    display_texts=extract_display_text(sentence),
                    characters=visible_characters,
                    location=location,
                    image_prompt=prompt,
                    image_url=svg_data_url(panel_index, sentence, style, panel_type, shot_type),
                )
            )
    return panels[:24]


def paginate(panels: list[PanelUnit]) -> list[ComicPage]:
    pages: list[ComicPage] = []
    for index in range(0, len(panels), 4):
        page_number = len(pages) + 1
        pages.append(
            ComicPage(
                page_id=f"PAGE-{page_number:03d}",
                page_size="810x1074",
                panels=panels[index : index + 4],
            )
        )
    return pages


@dataclass
class BuiltPipeline:
    cleaned_text: str
    resolved_text: str
    characters: list[CharacterAsset]
    locations: list[LocationAsset]
    scenes: list[SceneUnit]
    scene_asset_snapshots: list[SceneAssetSnapshot]
    panels: list[PanelUnit]
    llm_status: Literal["done", "skipped"]
    llm_detail: str


def openai_post_json(
    settings: OpenAISettings,
    path: str,
    payload: dict[str, Any],
    timeout: float | None = None,
) -> dict[str, Any]:
    if not settings.api_key:
        raise RuntimeError("missing api key")
    effective_timeout = timeout if timeout is not None else settings.timeout
    if effective_timeout <= 0:
        effective_timeout = None

    try:
        with httpx.Client(
            trust_env=False,
            timeout=effective_timeout,
            headers=OPENAI_DEFAULT_HEADERS,
        ) as client:
            response = client.post(
                f"{settings.base_url}/{path.lstrip('/')}",
                headers={
                    "Authorization": f"Bearer {settings.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            response.raise_for_status()
            return response.json()
    except httpx.HTTPStatusError as exc:
        error_body = exc.response.text
        raise RuntimeError(f"HTTP {exc.response.status_code}: {short_text(error_body, 140)}") from exc
    except httpx.RequestError as exc:
        raise RuntimeError(f"network error: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError("invalid json response") from exc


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
                if not isinstance(part, dict):
                    continue
                text = part.get("text")
                if isinstance(text, str):
                    chunks.append(text)

    return "\n".join(chunk for chunk in chunks if chunk.strip()).strip()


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


def parse_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise
        parsed = json.loads(text[start : end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("LLM response must be a JSON object")
    return parsed


def pipeline_system_prompt() -> str:
    return (
        "你是灵漫AI的漫画生成管线编排器。你的任务是把中文小说正文转换为连续漫画生产所需的结构化节点结果。"
        "当前版本明确跳过安全检查，不要输出安全审核节点。只输出严格 JSON，不要 Markdown，不要解释。"
    )


def pipeline_user_prompt(
    request: GenerateRequest,
    cleaned_text: str,
    max_scenes: int,
    max_panels: int,
) -> str:
    return f"""
请基于小说正文生成漫画管线 JSON。风格：{request.style}

输出字段必须包含：
- cleaned_text: 清洗后的小说正文，删除广告、作者有话说、站外链接等无关内容，不改写剧情。
- resolved_text: 消解模糊指代后的正文，可轻微补足角色指代，但不要新增剧情。
- characters: 数组，最多 8 个。每项包含 name、role_type、appearance、state。
- locations: 数组，最多 6 个。每项包含 name、visual_anchor、mutable_factors。
- scenes: 数组，最多 {max_scenes} 个。每项包含 scene_text、summary。
- panels: 数组，最多 {max_panels} 个。每项包含 scene_index、panel_type、shot_type、plot_content、original_text、display_texts、characters、location、image_prompt。

display_texts 每项包含 text、text_type、speaker、placement_hint。text_type 只能是 dialogue、monologue、narration、emotion、sfx。
resolved_text 需要由你根据 cleaned_text 通读全文后完成模糊指代消解，只替换能明确判断的人物指代；对白内容不要改写。
characters、locations、scenes、panels 都必须基于 resolved_text 生成。
image_prompt 要适合给图片模型生成竖向连续漫画分镜，强调角色一致性、地点一致性、镜头、动作和画面内容。

清洗后的小说正文：
{cleaned_text}
""".strip()


def call_llm_pipeline_payload(
    request: GenerateRequest,
    cleaned_text: str,
    request_id: str,
) -> tuple[dict[str, Any] | None, Literal["done", "skipped"], str]:
    settings = get_openai_settings()
    if not settings.api_key:
        set_progress(request_id, "local_fallback", "未配置 API key，跳过 LLM 调用并使用本地规则")
        return None, "skipped", "未配置 API_KEY / OPENAI_API_KEY，已使用本地规则生成节点"

    system_prompt = pipeline_system_prompt()
    llm_cleaned = cleaned_text
    if settings.text_max_chars > 0 and len(cleaned_text) > settings.text_max_chars:
        llm_cleaned = cleaned_text[: settings.text_max_chars]
        set_progress(
            request_id,
            "llm_pipeline",
            f"测试模式截断 LLM 输入：{len(cleaned_text)} 字 -> {len(llm_cleaned)} 字",
        )
    user_prompt = pipeline_user_prompt(
        request,
        llm_cleaned,
        max_scenes=settings.pipeline_max_scenes,
        max_panels=settings.pipeline_max_panels,
    )
    attempts: list[tuple[str, str, dict[str, Any]]] = [
        (
            "Responses API",
            "responses",
            {
                "model": settings.text_model,
                "input": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "text": {"format": {"type": "json_object"}},
            },
        ),
        (
            "Chat Completions API（JSON）",
            "chat/completions",
            {
                "model": settings.text_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "response_format": {"type": "json_object"},
            },
        ),
    ]

    errors: list[str] = []
    total_attempts = len(attempts)
    for index, (label, path, payload) in enumerate(attempts, start=1):
        try:
            timeout_text = "不设超时" if settings.text_timeout <= 0 else f"超时 {settings.text_timeout:g}s"
            set_progress(
                request_id,
                "llm_pipeline",
                f"正在调用 {settings.text_model}：{label}（{index}/{total_attempts}，{timeout_text}）",
            )
            response = openai_post_json(settings, path, payload, timeout=settings.text_timeout)
            raw_text = extract_response_text(response) if path == "responses" else extract_chat_text(response)
            set_progress(request_id, "parse_llm_payload", f"{label} 已返回，正在解析 JSON")
            parsed = parse_json_object(raw_text)
            set_progress(request_id, "parse_llm_payload", f"结构化节点解析完成：{label}")
            return parsed, "done", f"已调用 {settings.text_model} 生成结构化节点（{label}）"
        except (RuntimeError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"{label}: {exc}")
            set_progress(request_id, "llm_pipeline", f"{label} 失败，准备尝试下一个接口：{short_text(str(exc), 100)}")

    reason = short_text(errors[-1] if errors else "unknown error", 120)
    set_progress(request_id, "local_fallback", f"LLM 结构化解析失败，使用本地规则：{reason}")
    return None, "skipped", f"调用 {settings.text_model} 失败，已使用本地规则生成节点：{reason}"


def call_llm_node_payload(
    node_key: str,
    node_name: str,
    system_prompt: str,
    user_prompt: str,
    request_id: str,
) -> tuple[dict[str, Any] | None, Literal["done", "skipped"], str]:
    settings = get_openai_settings()
    if not settings.api_key:
        set_progress(request_id, "local_fallback", f"未配置 API key，跳过 {node_name}")
        return None, "skipped", f"{node_name} 未配置 API key，已使用本地规则"

    timeout_text = "不设超时" if settings.text_timeout <= 0 else f"超时 {settings.text_timeout:g}s"
    payload = {
        "model": settings.text_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "response_format": {"type": "json_object"},
    }
    try:
        set_progress(request_id, node_key, f"正在调用 {settings.text_model}：{node_name}（Chat Completions JSON，{timeout_text}）")
        response = openai_post_json(settings, "chat/completions", payload, timeout=settings.text_timeout)
        raw_text = extract_chat_text(response)
        parsed = parse_json_object(raw_text)
        set_progress(request_id, node_key, f"{node_name} 完成")
        return parsed, "done", f"{node_name} 已调用 {settings.text_model} 成功"
    except (RuntimeError, ValueError, json.JSONDecodeError) as exc:
        reason = short_text(str(exc), 140)
        set_progress(request_id, "local_fallback", f"{node_name} 失败，使用本地兜底：{reason}")
        return None, "skipped", f"{node_name} 失败，已使用本地规则：{reason}"


def llm_node_system_prompt(node_name: str) -> str:
    return (
        f"你是灵漫AI漫画生成管线的{node_name}。"
        "只输出严格 JSON，不要 Markdown，不要解释，不要输出无关字段。"
    )


def maybe_truncate_for_llm(text: str, request_id: str, label: str) -> str:
    settings = get_openai_settings()
    if settings.text_max_chars > 0 and len(text) > settings.text_max_chars:
        truncated = text[: settings.text_max_chars]
        set_progress(request_id, "llm_pipeline", f"{label} 截断 LLM 输入：{len(text)} 字 -> {len(truncated)} 字")
        return truncated
    return text


def call_llm_resolve_text(cleaned_text: str, local_resolved: str, request_id: str) -> tuple[str, Literal["done", "skipped"], str]:
    llm_text = maybe_truncate_for_llm(cleaned_text, request_id, "指代消解节点")
    user_prompt = f"""
请对下面小说正文做模糊指代消解。

规则：
- 只替换能明确判断的 他/她/对方/那人/少年/女孩 等指代。
- 不要改写对白内容，不要新增剧情。
- 如果无法判断，保留原文。
- 输出 JSON：{{"resolved_text": "..."}}

小说正文：
{llm_text}
""".strip()
    payload, status, detail = call_llm_node_payload(
        "llm_resolve",
        "指代消解节点",
        llm_node_system_prompt("指代消解节点"),
        user_prompt,
        request_id,
    )
    if not payload:
        return local_resolved, status, detail
    resolved = as_text(payload.get("resolved_text"), local_resolved)
    return resolved or local_resolved, status, detail


def call_llm_assets(
    resolved_text: str,
    request_id: str,
) -> tuple[list[CharacterAsset], list[LocationAsset], Literal["done", "skipped"], str]:
    llm_text = maybe_truncate_for_llm(resolved_text, request_id, "基础资产节点")
    user_prompt = f"""
请从小说正文中识别全章基础资产，只识别真实角色和真实地点。

输出 JSON：
{{
  "characters": [
    {{"name": "角色名", "role_type": "主要角色/剧情角色/配角", "appearance": "稳定外观锚点", "state": "基础状态"}}
  ],
  "locations": [
    {{"name": "地点名", "visual_anchor": "稳定空间和视觉锚点", "mutable_factors": ["时间", "光线", "天气"]}}
  ]
}}

规则：
- 不要把“少年、男人、女孩、一个人、公交、看见公交、站在公交”等短语误当角色，除非原文明示为固定称呼。
- characters 最多 8 个，locations 最多 6 个。
- appearance 不明确时写“原文未明确”，不要编造复杂设定。

小说正文：
{llm_text}
""".strip()
    payload, status, detail = call_llm_node_payload(
        "llm_assets",
        "基础资产识别节点",
        llm_node_system_prompt("基础资产识别节点"),
        user_prompt,
        request_id,
    )
    if not payload:
        return extract_characters(resolved_text), extract_locations(resolved_text), status, detail
    characters = coerce_characters(payload.get("characters"), resolved_text)
    locations = coerce_locations(payload.get("locations"), resolved_text)
    return characters, locations, status, detail


def assets_summary(characters: list[CharacterAsset], locations: list[LocationAsset]) -> str:
    character_text = "、".join(f"{character.character_id}:{character.name}" for character in characters) or "无"
    location_text = "、".join(f"{location.location_id}:{location.name}" for location in locations) or "无"
    return f"角色：{character_text}\n地点：{location_text}"


def call_llm_scenes(
    resolved_text: str,
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
    request_id: str,
) -> tuple[list[SceneUnit], Literal["done", "skipped"], str]:
    settings = get_openai_settings()
    llm_text = maybe_truncate_for_llm(resolved_text, request_id, "场景分解节点")
    user_prompt = f"""
请把小说正文拆成剧情场景。

拆分依据：
- 时间变化
- 地点变化
- 人物组合变化
- 剧情目标变化
- 情绪冲突变化

输出 JSON：
{{
  "scenes": [
    {{"scene_text": "场景原文", "summary": "场景摘要"}}
  ]
}}

规则：
- 最多 {settings.pipeline_max_scenes} 个场景。
- scene_text 必须来自原文，不要新增剧情。
- 不要拆成单句，场景是连续剧情段落。

已识别资产：
{assets_summary(characters, locations)}

小说正文：
{llm_text}
""".strip()
    payload, status, detail = call_llm_node_payload(
        "llm_scenes",
        "场景分解节点",
        llm_node_system_prompt("场景分解节点"),
        user_prompt,
        request_id,
    )
    if not payload:
        return split_scenes(resolved_text), status, detail
    scenes = coerce_scenes(payload.get("scenes"), resolved_text, max_scenes=settings.pipeline_max_scenes)
    return scenes, status, detail


def scene_snapshot_summary(snapshot: SceneAssetSnapshot | None) -> str:
    if not snapshot:
        return "无场景资产快照"
    character_lines = [
        f"{state.character_id}/{state.state_id}/{state.name}: 外观={state.appearance}; 服装={state.clothing}; 发型={state.hair}; 道具={'、'.join(state.props) or '无'}"
        for state in snapshot.character_states
    ]
    location_line = "无地点"
    if snapshot.location_state:
        location_line = (
            f"{snapshot.location_state.location_id}/{snapshot.location_state.state_id}/{snapshot.location_state.name}: "
            f"时间={snapshot.location_state.time}; 光线={snapshot.location_state.lighting}; 天气={snapshot.location_state.weather}"
        )
    return "角色状态：\n" + ("\n".join(character_lines) or "无") + "\n地点状态：\n" + location_line


def renumber_panels(panels: list[PanelUnit], start_index: int, style: str) -> list[PanelUnit]:
    for offset, panel in enumerate(panels, start=start_index):
        panel.panel_id = f"P{offset:03d}"
        panel.image_url = svg_data_url(offset, panel.original_text, style, panel.panel_type, panel.shot_type)
    return panels


def call_llm_panels_for_scene(
    scene: SceneUnit,
    scene_index: int,
    snapshot: SceneAssetSnapshot | None,
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
    style: str,
    request_id: str,
) -> tuple[list[PanelUnit], Literal["done", "skipped"], str]:
    user_prompt = f"""
请把当前场景拆成漫画分镜。

输出 JSON：
{{
  "panels": [
    {{
      "panel_type": "建立镜头/动作推进/对白推进/情绪反应/信息线索",
      "shot_type": "远景/中景/近景/特写/动态镜头",
      "plot_content": "这一格画什么",
      "original_text": "对应原文",
      "display_texts": [
        {{"text": "必须画进漫画里的对白/旁白/音效", "text_type": "dialogue", "speaker": "说话人", "placement_hint": "对话气泡"}}
      ],
      "characters": ["角色名"],
      "location": "地点名",
      "image_prompt": "给图片模型的画面提示词"
    }}
  ]
}}

规则：
- 当前场景生成 2-4 个分镜。
- display_texts 只放最终画面必须出现的文字，如对白、旁白、音效。
- 对白必须进入 display_texts，不要丢失。
- image_prompt 强调连续漫画、角色一致性、地点一致性、镜头、动作、表情。
- 不要输出 scene_id/panel_id，后端会补。

风格：{style}
全章资产：
{assets_summary(characters, locations)}

当前场景资产快照：
{scene_snapshot_summary(snapshot)}

当前场景原文：
{scene.scene_text}
""".strip()
    payload, status, detail = call_llm_node_payload(
        "llm_panels",
        f"分镜拆解节点 S{scene_index:03d}",
        llm_node_system_prompt("分镜拆解节点"),
        user_prompt,
        request_id,
    )
    if not payload:
        local_panels = build_panels([scene], characters, locations, style)[:4]
        for panel in local_panels:
            panel.scene_id = scene.scene_id
        return local_panels, status, detail

    panels = coerce_panels(
        payload.get("panels"),
        [scene],
        characters,
        locations,
        style,
        max_panels=4,
    )
    for panel in panels:
        panel.scene_id = scene.scene_id
    return panels[:4], status, detail


def as_text(value: Any, fallback: str = "") -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if value is None:
        return fallback
    return str(value).strip() or fallback


def as_string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [as_text(item) for item in value if as_text(item)]
    if isinstance(value, str) and value.strip():
        return [item.strip() for item in re.split(r"[、,，/]", value) if item.strip()]
    return []


def coerce_characters(value: Any, resolved_text: str) -> list[CharacterAsset]:
    characters: list[CharacterAsset] = []
    if isinstance(value, list):
        for index, item in enumerate(value[:8], start=1):
            if not isinstance(item, dict):
                continue
            name = as_text(item.get("name"))
            if not name:
                continue
            characters.append(
                CharacterAsset(
                    character_id=f"C{index:03d}",
                    name=name,
                    role_type=as_text(item.get("role_type"), "剧情角色"),
                    appearance=as_text(item.get("appearance"), "基础外观待生成定妆图确认"),
                    state=as_text(item.get("state"), "沿用角色基础设定，随分镜更新表情与动作"),
                )
            )
    return characters or extract_characters(resolved_text)


def coerce_locations(value: Any, resolved_text: str) -> list[LocationAsset]:
    locations: list[LocationAsset] = []
    if isinstance(value, list):
        for index, item in enumerate(value[:6], start=1):
            if not isinstance(item, dict):
                continue
            name = as_text(item.get("name"))
            if not name:
                continue
            mutable_factors = as_string_list(item.get("mutable_factors")) or ["时间", "光线", "天气", "镜头角度"]
            locations.append(
                LocationAsset(
                    location_id=f"L{index:03d}",
                    name=name,
                    visual_anchor=as_text(item.get("visual_anchor"), "保持空间布局、主色调和核心道具一致"),
                    mutable_factors=mutable_factors,
                )
            )
    return locations or extract_locations(resolved_text)


def coerce_scenes(value: Any, resolved_text: str, max_scenes: int = 8) -> list[SceneUnit]:
    scenes: list[SceneUnit] = []
    if isinstance(value, list):
        for index, item in enumerate(value[:max_scenes], start=1):
            if isinstance(item, dict):
                scene_text = as_text(item.get("scene_text") or item.get("text"))
                summary = as_text(item.get("summary"), short_text(scene_text, 42))
            else:
                scene_text = as_text(item)
                summary = short_text(scene_text, 42)
            if not scene_text:
                continue
            scenes.append(SceneUnit(scene_id=f"S{index:03d}", scene_text=scene_text, summary=summary))
    return scenes or split_scenes(resolved_text)


def coerce_display_texts(value: Any) -> list[DisplayText]:
    texts: list[DisplayText] = []
    if isinstance(value, list):
        for item in value[:4]:
            if not isinstance(item, dict):
                continue
            text = as_text(item.get("text"))
            if not text:
                continue
            text_type = as_text(item.get("text_type"), "dialogue")
            if text_type not in TEXT_TYPES:
                text_type = "dialogue"
            texts.append(
                DisplayText(
                    text=text,
                    text_type=text_type,  # type: ignore[arg-type]
                    speaker=as_text(item.get("speaker")),
                    placement_hint=as_text(item.get("placement_hint"), "对话气泡"),
                )
            )
    return texts


def scene_id_for_panel(item: dict[str, Any], index: int, scenes: list[SceneUnit]) -> str:
    if not scenes:
        return "S001"
    scene_ids = {scene.scene_id for scene in scenes}
    raw_scene_id = as_text(item.get("scene_id"))
    if raw_scene_id in scene_ids:
        return raw_scene_id
    if raw_scene_id.isdigit():
        scene_index = int(raw_scene_id)
        if 1 <= scene_index <= len(scenes):
            return scenes[scene_index - 1].scene_id
    raw_scene_index = item.get("scene_index")
    if isinstance(raw_scene_index, int) and 1 <= raw_scene_index <= len(scenes):
        return scenes[raw_scene_index - 1].scene_id
    return scenes[min(index - 1, len(scenes) - 1)].scene_id


def coerce_panels(
    value: Any,
    scenes: list[SceneUnit],
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
    style: str,
    max_panels: int = 24,
) -> list[PanelUnit]:
    panels: list[PanelUnit] = []
    known_names = [character.name for character in characters]
    default_location = locations[0].name if locations else "未明确地点"

    if isinstance(value, list):
        for index, item in enumerate(value[:max_panels], start=1):
            if not isinstance(item, dict):
                continue
            original_text = as_text(item.get("original_text"), as_text(item.get("plot_content"), ""))
            if not original_text:
                continue
            plot_content = as_text(item.get("plot_content"), short_text(original_text, 72))
            panel_type = as_text(item.get("panel_type"), "剧情推进")
            shot_type = as_text(item.get("shot_type"), "中景")
            visible_characters = as_string_list(item.get("characters"))
            if not visible_characters:
                visible_characters = [name for name in known_names if name in original_text] or known_names[:1]
            location = as_text(item.get("location"), default_location)
            image_prompt = as_text(
                item.get("image_prompt"),
                (
                    f"{style}，{shot_type}，{panel_type}，画面表现：{short_text(original_text, 72)}；"
                    f"角色：{'、'.join(visible_characters)}；地点：{location}；保持连续漫画角色与场景一致。"
                ),
            )
            panels.append(
                PanelUnit(
                    panel_id=f"P{index:03d}",
                    scene_id=scene_id_for_panel(item, index, scenes),
                    panel_type=panel_type,
                    shot_type=shot_type,
                    plot_content=plot_content,
                    original_text=original_text,
                    display_texts=coerce_display_texts(item.get("display_texts")) or extract_display_text(original_text),
                    characters=visible_characters,
                    location=location,
                    image_prompt=image_prompt,
                    image_url=svg_data_url(index, original_text, style, panel_type, shot_type),
                )
            )

    return panels or build_panels(scenes, characters, locations, style)


def build_pipeline(request: GenerateRequest, request_id: str) -> BuiltPipeline:
    settings = get_openai_settings()
    set_progress(request_id, "clean_text", "正在清洗小说正文")
    preprocessed = preprocess_text(request.novel_text)
    local_cleaned = preprocessed.cleaned_text
    local_resolved = preprocessed.resolved_text
    set_progress(request_id, "clean_text", f"文本清洗完成，正文长度 {len(local_cleaned)} 字")
    set_progress(request_id, "llm_pipeline", "文本结构化改为分节点调用：指代消解 -> 基础资产 -> 场景分解 -> 分镜拆解")

    node_details: list[str] = []
    node_statuses: list[Literal["done", "skipped"]] = []

    resolved, status, detail = call_llm_resolve_text(local_cleaned, local_resolved, request_id)
    node_statuses.append(status)
    node_details.append(detail)

    characters, locations, status, detail = call_llm_assets(resolved, request_id)
    node_statuses.append(status)
    node_details.append(detail)
    set_progress(request_id, "llm_assets", f"基础资产完成：{len(characters)} 个角色，{len(locations)} 个地点")

    scenes, status, detail = call_llm_scenes(resolved, characters, locations, request_id)
    node_statuses.append(status)
    node_details.append(detail)
    set_progress(request_id, "llm_scenes", f"场景分解完成：{len(scenes)} 个场景")

    scene_asset_snapshots = build_scene_asset_snapshots(scenes, characters, locations)
    set_progress(request_id, "asset_snapshots", f"场景资产快照完成：{len(scene_asset_snapshots)} 个场景")
    snapshots_by_scene = {snapshot.scene_id: snapshot for snapshot in scene_asset_snapshots}

    panels: list[PanelUnit] = []
    panel_budget = max(1, settings.pipeline_max_panels)
    for scene_index, scene in enumerate(scenes, start=1):
        if len(panels) >= panel_budget:
            break
        remaining = panel_budget - len(panels)
        scene_panels, status, detail = call_llm_panels_for_scene(
            scene,
            scene_index,
            snapshots_by_scene.get(scene.scene_id),
            characters,
            locations,
            request.style,
            request_id,
        )
        node_statuses.append(status)
        node_details.append(detail)
        panels.extend(scene_panels[:remaining])

    if not panels:
        set_progress(request_id, "local_fallback", "所有分镜节点都未产出，使用本地分镜兜底")
        panels = build_panels(scenes, characters, locations, request.style)[:panel_budget]

    panels = renumber_panels(panels, 1, request.style)
    panels = apply_asset_refs_to_panels(panels, scene_asset_snapshots)
    set_progress(request_id, "parse_llm_payload", f"分节点整理完成：{len(characters)} 个角色，{len(scenes)} 个场景，{len(panels)} 个分镜")

    llm_status: Literal["done", "skipped"] = "done" if all(item == "done" for item in node_statuses) else "skipped"
    success_count = sum(1 for item in node_statuses if item == "done")
    llm_detail = f"分节点 LLM 完成：成功 {success_count}/{len(node_statuses)} 个节点。{short_text('；'.join(node_details), 220)}"
    return BuiltPipeline(local_cleaned, resolved, characters, locations, scenes, scene_asset_snapshots, panels, llm_status, llm_detail)


def apply_generated_images(
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
    snapshots: list[SceneAssetSnapshot],
    panels: list[PanelUnit],
    style: str,
    request_id: str,
    on_update: Any | None = None,
) -> tuple[Literal["done", "skipped"], str]:
    settings = get_openai_settings()
    if not panels:
        set_progress(request_id, "image_generation", "没有可生成图片的分镜")
        if on_update:
            on_update("skipped", "没有可生成图片的分镜")
        return "skipped", "没有可生成图片的分镜"
    if not settings.image_api_keys:
        set_progress(request_id, "image_generation", "未配置图片 API key，跳过图片生成")
        for panel in panels:
            panel.image_status = "skipped"
            panel.image_error = "未配置图片 API key，保留占位图"
        if on_update:
            on_update("skipped", "未配置 OPENAI_IMAGE_API_KEYS / OPENAI_IMAGE_API_KEY，当前使用占位图和图片 prompt")
        return "skipped", "未配置 OPENAI_IMAGE_API_KEYS / OPENAI_IMAGE_API_KEY，当前使用占位图和图片 prompt"
    if settings.image_max_panels == 0:
        set_progress(request_id, "image_generation", "图片生成数量配置为 0，跳过图片生成")
        for panel in panels:
            panel.image_status = "skipped"
            panel.image_error = "图片生成数量配置为 0，保留占位图"
        if on_update:
            on_update("skipped", "图片生成数量配置为 0，当前使用占位图和图片 prompt")
        return "skipped", "图片生成数量配置为 0，当前使用占位图和图片 prompt"

    if settings.image_max_panels and settings.image_max_panels > 0:
        target_panels = panels[: min(settings.image_max_panels, len(panels))]
    else:
        target_panels = panels
    for panel in panels:
        if panel not in target_panels:
            panel.image_status = "skipped"
            panel.image_error = "未进入本次图片生成范围，保留占位图"
    if on_update:
        on_update("skipped", "分镜结构已生成，将按分镜需要生成主要角色/地点参考图")
    set_progress(
        request_id,
        "image_generation",
        f"准备调用 {settings.image_model} 生成 {len(target_panels)} 张图片，总分镜 {len(panels)} 个；图片 key {len(settings.image_api_keys)} 个轮换；单张超时 {settings.image_timeout:g}s，失败重试 {settings.image_retries} 次",
    )
    generated = 0
    errors: list[str] = []
    last_reference_detail = "尚未生成参考图"
    for index, panel in enumerate(target_panels, start=1):
        _reference_status, reference_detail = ensure_panel_reference_images(
            settings,
            openai_post_json,
            characters,
            locations,
            panel,
            style,
            request_id,
            set_progress,
        )
        last_reference_detail = reference_detail
        if on_update:
            on_update("skipped", reference_detail)
        total_attempts = settings.image_retries + 1
        last_error = ""
        for attempt in range(1, total_attempts + 1):
            set_progress(
                request_id,
                "image_generation",
                f"正在生成 {panel.panel_id} 图片（{index}/{len(target_panels)}，尝试 {attempt}/{total_attempts}）：{settings.image_model}",
            )
            try:
                panel.image_url = generate_panel_image(settings, openai_post_json, panel, style)
                panel.image_status = "generated"
                panel.image_error = ""
                generated += 1
                set_progress(request_id, "image_generation", f"{panel.panel_id} 图片生成完成")
                if on_update:
                    on_update("done", f"{reference_detail}；已生成 {generated}/{len(target_panels)} 张分镜图")
                break
            except RuntimeError as exc:
                last_error = str(exc)
                errors.append(last_error)
                if attempt < total_attempts:
                    set_progress(
                        request_id,
                        "image_generation",
                        f"{panel.panel_id} 图片生成失败，准备重试：{short_text(last_error, 120)}",
                    )
                else:
                    panel.image_status = "failed"
                    panel.image_error = short_text(last_error, 220)
                    set_progress(request_id, "image_generation", f"{panel.panel_id} 图片生成失败：{short_text(last_error, 120)}")
                    if on_update:
                        on_update("skipped", f"{reference_detail}；{panel.panel_id} 图片生成失败：{short_text(last_error, 120)}")

    if generated:
        failed = sum(1 for panel in panels if panel.image_status == "failed")
        skipped = sum(1 for panel in panels if panel.image_status == "skipped")
        suffix_parts = []
        if failed:
            suffix_parts.append(f"失败 {failed} 张")
        if skipped:
            suffix_parts.append(f"跳过 {skipped} 张")
        suffix = f"，{ '，'.join(suffix_parts) }保留占位图" if suffix_parts else ""
        set_progress(request_id, "image_generation", f"图片生成完成：成功 {generated} 张{suffix}")
        return "done", f"{last_reference_detail}；已调用 {settings.image_model} 生成 {generated} 张分镜图{suffix}"

    reason = short_text(errors[-1] if errors else "未返回图片", 120)
    set_progress(request_id, "image_generation", f"图片生成失败，使用占位图：{reason}")
    return "skipped", f"{last_reference_detail}；调用 {settings.image_model} 失败，当前使用占位图和图片 prompt：{reason}"


def make_generate_response(
    request_id: str,
    request: GenerateRequest,
    built: BuiltPipeline,
    image_status: Literal["done", "skipped"],
    image_detail: str,
) -> GenerateResponse:
    pages = paginate(built.panels)
    title = request.chapter_title or (short_text(built.cleaned_text, 18) if built.cleaned_text else "新漫画")
    return GenerateResponse(
        request_id=request_id,
        generated_at=datetime.now(timezone.utc).isoformat(),
        title=title,
        skipped_safety_check=True,
        pipeline=[
            PipelineStep(key="llm_pipeline", name="LLM结构化解析", status=built.llm_status, detail=built.llm_detail),
            PipelineStep(key="clean_text", name="文本清洗", status="done", detail="已输出清洗后的小说正文"),
            PipelineStep(key="resolve_mentions", name="模糊指代处理", status="done", detail="已输出指代消解后的正文"),
            PipelineStep(key="extract_characters", name="角色资产提取", status="done", detail=f"生成 {len(built.characters)} 个角色资产"),
            PipelineStep(key="extract_locations", name="地点资产提取", status="done", detail=f"生成 {len(built.locations)} 个地点资产"),
            PipelineStep(key="split_scenes", name="漫画场景分解", status="done", detail=f"拆分 {len(built.scenes)} 个场景"),
            PipelineStep(key="asset_snapshots", name="场景资产快照", status="done", detail=f"生成 {len(built.scene_asset_snapshots)} 个场景资产快照"),
            PipelineStep(key="asset_reference_images", name="按需参考图生成", status=image_status, detail="仅为当前分镜需要的主要角色和地点生成参考图"),
            PipelineStep(key="split_panels", name="分镜剧情拆解", status="done", detail=f"生成 {len(built.panels)} 个分镜"),
            PipelineStep(key="image_generation", name="分镜图片生成", status=image_status, detail=image_detail),
        ],
        cleaned_text=built.cleaned_text,
        resolved_text=built.resolved_text,
        characters=built.characters,
        locations=built.locations,
        scenes=built.scenes,
        scene_asset_snapshots=built.scene_asset_snapshots,
        panels=built.panels,
        pages=pages,
    )


@app.get("/health")
def health() -> dict[str, str]:
    settings = get_openai_settings()
    return {
        "status": "ok",
        "text_model": settings.text_model,
        "image_model": settings.image_model,
        "text_base_url": settings.base_url,
        "image_base_url": settings.image_base_url,
        "text_max_chars": str(settings.text_max_chars),
        "pipeline_max_scenes": str(settings.pipeline_max_scenes),
        "pipeline_max_panels": str(settings.pipeline_max_panels),
        "image_max_panels": str(settings.image_max_panels) if settings.image_max_panels is not None else "all",
        "image_prompt_max_chars": str(settings.image_prompt_max_chars),
        "image_timeout": str(settings.image_timeout),
        "image_retries": str(settings.image_retries),
        "text_timeout": "none" if settings.text_timeout <= 0 else str(settings.text_timeout),
        "api_key": "configured" if settings.api_key else "missing",
        "image_api_keys": str(len(settings.image_api_keys)),
    }


@app.get("/api/progress/latest", response_model=JobProgress | None)
def latest_progress() -> JobProgress | None:
    return get_latest_progress()


@app.get("/api/progress/{request_id}", response_model=JobProgress)
def progress_by_request(request_id: str) -> JobProgress:
    progress = get_progress(request_id)
    if not progress:
        raise HTTPException(status_code=404, detail="progress not found")
    return progress


@app.get("/api/results", response_model=list[ResultSummary])
def result_history() -> list[ResultSummary]:
    return list_saved_results()


@app.get("/api/result/{request_id}", response_model=GenerateResponse)
def result_by_request(request_id: str) -> GenerateResponse:
    result = get_result(request_id)
    if not result:
        raise HTTPException(status_code=404, detail="result not found")
    return result


@app.delete("/api/result/{request_id}")
def delete_result_by_request(request_id: str) -> dict[str, bool]:
    deleted = delete_result(request_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="result not found")
    return {"deleted": True}


@app.post("/api/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest) -> GenerateResponse:
    request_id = request.request_id or uuid4().hex
    set_progress(request_id, "received", f"收到生成请求，正文长度 {len(request.novel_text)} 字，风格：{request.style}")

    try:
        built = build_pipeline(request, request_id)
        initial_detail = "分镜结构已生成，正在生成角色/地点参考图和分镜图片"
        set_result(request_id, make_generate_response(request_id, request, built, "skipped", initial_detail))

        def publish_partial(image_status: Literal["done", "skipped"], image_detail: str) -> None:
            set_result(request_id, make_generate_response(request_id, request, built, image_status, image_detail))

        image_status, image_detail = apply_generated_images(
            built.characters,
            built.locations,
            built.scene_asset_snapshots,
            built.panels,
            request.style,
            request_id,
            publish_partial,
        )
        set_progress(request_id, "paginate", f"正在整理漫画页，分镜数量 {len(built.panels)}")
    except Exception as exc:
        set_progress(request_id, "failed", f"生成失败：{short_text(str(exc), 140)}", status="failed")
        raise

    response = make_generate_response(request_id, request, built, image_status, image_detail)
    set_result(request_id, response)
    set_progress(request_id, "completed", f"生成完成：{len(built.panels)} 个分镜，{len(response.pages)} 页", status="done")
    return response
