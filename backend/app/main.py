from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from typing import Literal
from urllib.parse import quote

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


app = FastAPI(title="Lingman AI Pipeline", version="0.1.0")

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


class GenerateRequest(BaseModel):
    novel_text: str = Field(min_length=1)
    style: str = "国漫电影感"
    chapter_title: str | None = None


class PipelineStep(BaseModel):
    key: str
    name: str
    status: Literal["done", "skipped"]
    detail: str


class CharacterAsset(BaseModel):
    character_id: str
    name: str
    role_type: str
    appearance: str
    state: str


class LocationAsset(BaseModel):
    location_id: str
    name: str
    visual_anchor: str
    mutable_factors: list[str]


class SceneUnit(BaseModel):
    scene_id: str
    scene_text: str
    summary: str


class DisplayText(BaseModel):
    text: str
    text_type: Literal["dialogue", "monologue", "narration", "emotion", "sfx"]
    speaker: str = ""
    placement_hint: str


class PanelUnit(BaseModel):
    panel_id: str
    scene_id: str
    panel_type: str
    shot_type: str
    plot_content: str
    original_text: str
    display_texts: list[DisplayText]
    characters: list[str]
    location: str
    image_prompt: str
    image_url: str


class ComicPage(BaseModel):
    page_id: str
    page_size: str
    panels: list[PanelUnit]


class GenerateResponse(BaseModel):
    generated_at: str
    title: str
    skipped_safety_check: bool
    pipeline: list[PipelineStep]
    cleaned_text: str
    resolved_text: str
    characters: list[CharacterAsset]
    locations: list[LocationAsset]
    scenes: list[SceneUnit]
    panels: list[PanelUnit]
    pages: list[ComicPage]


BOILERPLATE_PATTERNS = [
    r"作者有话说[:：]?.*",
    r"求收藏.*",
    r"求推荐票.*",
    r"最新网址[:：]?.*",
    r"本章未完.*",
    r"上一章\s*下一章",
]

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
    "说",
    "问",
    "喊",
    "看",
    "走",
    "站",
    "笑",
    "皱眉",
    "回头",
    "抬头",
    "低声",
    "沉默",
    "伸手",
    "推开",
)

SPEECH_VERBS = ("说", "问", "喊", "低声说", "轻声说", "冷冷说", "笑着说", "皱眉说")


def clean_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    for pattern in BOILERPLATE_PATTERNS:
        text = re.sub(pattern, "", text)
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    return "\n".join(lines)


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
        name = match.group(1)
        if name not in names and not any(word in name for word in LOCATION_WORDS):
            names.append(name)
    for speaker in re.findall(r"([\u4e00-\u9fff]{2,4})(?:说|问|喊)?[：:「\"]", text):
        normalized = normalize_character_name(speaker)
        if normalized and normalized not in names:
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
        current.append(paragraph)
        transition = any(keyword in paragraph for keyword in ["第二天", "次日", "夜里", "清晨", "来到", "进入", "离开"])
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
    for verb in sorted(SPEECH_VERBS, key=len, reverse=True):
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
        for sentence in sentences[:5]:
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


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest) -> GenerateResponse:
    cleaned = clean_text(request.novel_text)
    resolved = cleaned
    characters = extract_characters(resolved)
    locations = extract_locations(resolved)
    scenes = split_scenes(resolved)
    panels = build_panels(scenes, characters, locations, request.style)
    pages = paginate(panels)

    title = request.chapter_title or (short_text(cleaned, 18) if cleaned else "新漫画")
    return GenerateResponse(
        generated_at=datetime.now(timezone.utc).isoformat(),
        title=title,
        skipped_safety_check=True,
        pipeline=[
            PipelineStep(key="clean_text", name="文本清洗", status="done", detail="已整理空行、广告和无关尾注"),
            PipelineStep(key="resolve_mentions", name="模糊指代处理", status="done", detail="初版保留原文，后续接入模型消解"),
            PipelineStep(key="extract_characters", name="角色资产提取", status="done", detail=f"生成 {len(characters)} 个角色资产"),
            PipelineStep(key="extract_locations", name="地点资产提取", status="done", detail=f"生成 {len(locations)} 个地点资产"),
            PipelineStep(key="split_scenes", name="漫画场景分解", status="done", detail=f"拆分 {len(scenes)} 个场景"),
            PipelineStep(key="split_panels", name="分镜剧情拆解", status="done", detail=f"生成 {len(panels)} 个分镜"),
            PipelineStep(key="image_generation", name="分镜图片生成", status="done", detail="初版返回可视化占位图和图片 prompt"),
        ],
        cleaned_text=cleaned,
        resolved_text=resolved,
        characters=characters,
        locations=locations,
        scenes=scenes,
        panels=panels,
        pages=pages,
    )
