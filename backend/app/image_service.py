from __future__ import annotations

import base64
import html
import re
from threading import Lock
from typing import Any, Callable, Literal
from urllib.parse import quote

import httpx

from .schemas import CharacterAsset, LocationAsset, PanelUnit, SceneAssetSnapshot


ProgressCallback = Callable[[str, str, str], Any]
IMAGE_KEY_LOCK = Lock()
IMAGE_KEY_CURSOR = 0


def short_text(text: str, max_len: int = 120) -> str:
    compact = re.sub(r"\s+", "", text)
    if len(compact) <= max_len:
        return compact
    return compact[:max_len] + "..."


def b64_or_url_to_data_url(value: str) -> str:
    if value.startswith("data:image/") or value.startswith("http://") or value.startswith("https://"):
        return value
    return f"data:image/png;base64,{value}"


def extract_image_url(response: dict[str, Any]) -> str:
    data = response.get("data")
    if not isinstance(data, list) or not data:
        raise RuntimeError("image response missing data")
    first = data[0]
    if not isinstance(first, dict):
        raise RuntimeError("image response malformed")
    b64_json = first.get("b64_json")
    if isinstance(b64_json, str) and b64_json:
        return f"data:image/png;base64,{b64_json}"
    image_url = first.get("url")
    if isinstance(image_url, str) and image_url:
        return image_url
    raise RuntimeError("image response missing url or b64_json")


def image_api_keys(settings: Any) -> list[str]:
    keys = list(getattr(settings, "image_api_keys", ()) or ())
    if not keys and getattr(settings, "api_key", ""):
        keys = [settings.api_key]
    return keys


def image_key_sequence(settings: Any) -> list[tuple[int, str]]:
    global IMAGE_KEY_CURSOR

    keys = image_api_keys(settings)
    if not keys:
        return []
    with IMAGE_KEY_LOCK:
        start = IMAGE_KEY_CURSOR % len(keys)
        IMAGE_KEY_CURSOR = (IMAGE_KEY_CURSOR + 1) % len(keys)
    return [((start + offset) % len(keys), keys[(start + offset) % len(keys)]) for offset in range(len(keys))]


def image_key_label(index: int) -> str:
    return f"image-key-{index + 1}"


def image_base_url(settings: Any) -> str:
    return getattr(settings, "image_base_url", "") or settings.base_url


def image_json_post_with_key(settings: Any, api_key: str, path: str, payload: dict[str, Any]) -> dict[str, Any]:
    with httpx.Client(
        trust_env=False,
        timeout=settings.image_timeout,
        headers={"User-Agent": "curl/8.0"},
    ) as client:
        response = client.post(
            f"{image_base_url(settings)}/{path.lstrip('/')}",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        response.raise_for_status()
        return response.json()


def image_multipart_post_with_key(
    settings: Any,
    api_key: str,
    path: str,
    data: dict[str, str],
    files: list[tuple[str, tuple[str, bytes, str]]],
) -> dict[str, Any]:
    with httpx.Client(trust_env=False, timeout=settings.image_timeout, headers={"User-Agent": "curl/8.0"}) as client:
        response = client.post(
            f"{image_base_url(settings)}/{path.lstrip('/')}",
            headers={"Authorization": f"Bearer {api_key}"},
            data=data,
            files=files,
        )
        response.raise_for_status()
        return response.json()


def format_image_error(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}: {short_text(exc.response.text, 140)}"
    if isinstance(exc, httpx.RequestError):
        return f"network error: {exc}"
    return str(exc)


def generate_image_from_text(settings: Any, openai_post_json: Callable[..., dict[str, Any]], prompt: str) -> str:
    sequence = image_key_sequence(settings)
    if not sequence:
        raise RuntimeError("missing image api key")

    errors: list[str] = []
    payload = {
        "model": settings.image_model,
        "prompt": prompt,
        "size": settings.image_size,
    }
    for index, api_key in sequence:
        try:
            response = image_json_post_with_key(settings, api_key, "images/generations", payload)
            return extract_image_url(response)
        except (httpx.HTTPStatusError, httpx.RequestError, RuntimeError) as exc:
            errors.append(f"{image_key_label(index)} {format_image_error(exc)}")
    raise RuntimeError("；".join(errors) or "image generation failed")


def data_url_to_file(data_url: str, filename: str) -> tuple[str, bytes, str]:
    if "," not in data_url:
        raise RuntimeError("reference image must be a data URL")
    header, payload = data_url.split(",", 1)
    media_type = "image/png"
    if ":" in header and ";" in header:
        media_type = header.split(":", 1)[1].split(";", 1)[0] or "image/png"
    return filename, base64.b64decode(payload), media_type


def generate_image_with_references(settings: Any, prompt: str, reference_images: list[str]) -> str:
    files = []
    for index, image in enumerate(reference_images[:8], start=1):
        if not image.startswith("data:image/"):
            continue
        files.append(("image[]", data_url_to_file(image, f"reference-{index}.png")))
    if not files:
        raise RuntimeError("no usable reference images")

    sequence = image_key_sequence(settings)
    if not sequence:
        raise RuntimeError("missing image api key")

    errors: list[str] = []
    data = {
        "model": settings.image_model,
        "prompt": prompt,
        "size": settings.image_size,
    }
    for index, api_key in sequence:
        try:
            response = image_multipart_post_with_key(settings, api_key, "images/edits", data, files)
            return extract_image_url(response)
        except (httpx.HTTPStatusError, httpx.RequestError, RuntimeError) as exc:
            errors.append(f"{image_key_label(index)} {format_image_error(exc)}")
    raise RuntimeError("；".join(errors) or "image edit failed")


def character_reference_prompt(character: CharacterAsset, style: str) -> str:
    return (
        f"生成角色定妆参考图，竖向半身像，单人，无对白文字。风格：{style}。"
        f"角色ID：{character.character_id}。姓名：{character.name}。角色类型：{character.role_type}。"
        f"稳定外观：{character.appearance}。基础状态：{character.state}。"
        "重点保持脸型、五官、发型、体型、年龄感清晰稳定，背景简单。"
    )


def location_reference_prompt(location: LocationAsset, style: str) -> str:
    return (
        f"生成漫画地点背景参考图，竖向构图，无人物，无对白文字。风格：{style}。"
        f"地点ID：{location.location_id}。地点：{location.name}。"
        f"视觉锚点：{location.visual_anchor}。可变化因素：{'、'.join(location.mutable_factors)}。"
        "重点保持空间布局、主色调、核心道具和背景结构清晰稳定。"
    )


def apply_reference_images_to_snapshots(
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
    snapshots: list[SceneAssetSnapshot],
) -> None:
    character_images = {character.character_id: character.reference_image for character in characters}
    location_images = {location.location_id: location.reference_image for location in locations}
    for snapshot in snapshots:
        for state in snapshot.character_states:
            state.reference_image = character_images.get(state.character_id, "")
            state.reference_status = "generated" if state.reference_image else "skipped"
            state.reference_error = "" if state.reference_image else "未生成角色参考图"
        if snapshot.location_state:
            snapshot.location_state.reference_image = location_images.get(snapshot.location_state.location_id, "")
            snapshot.location_state.reference_status = "generated" if snapshot.location_state.reference_image else "skipped"
            snapshot.location_state.reference_error = "" if snapshot.location_state.reference_image else "未生成地点参考图"


def is_primary_character(character: CharacterAsset) -> bool:
    text = f"{character.role_type}{character.state}".lower()
    primary_words = ("主角", "主要", "男主", "女主", "主线", "核心", "protagonist", "lead", "main")
    if any(word in text for word in primary_words):
        return True
    try:
        return int(character.character_id.lstrip("C")) <= 2
    except ValueError:
        return False


def find_character(characters: list[CharacterAsset], character_id: str) -> CharacterAsset | None:
    return next((character for character in characters if character.character_id == character_id), None)


def find_location(locations: list[LocationAsset], location_id: str) -> LocationAsset | None:
    return next((location for location in locations if location.location_id == location_id), None)


def sync_panel_reference_images(panel: PanelUnit, characters: list[CharacterAsset], locations: list[LocationAsset]) -> None:
    character_images = {character.character_id: character.reference_image for character in characters}
    location_images = {location.location_id: location.reference_image for location in locations}
    for character_ref in panel.character_refs:
        character_ref.reference_image = character_images.get(character_ref.character_id, "")
    if panel.location_ref:
        panel.location_ref.reference_image = location_images.get(panel.location_ref.location_id, "")


def ensure_panel_reference_images(
    settings: Any,
    openai_post_json: Callable[..., dict[str, Any]],
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
    panel: PanelUnit,
    style: str,
    request_id: str,
    set_progress: ProgressCallback,
) -> tuple[Literal["done", "skipped"], str]:
    if not image_api_keys(settings):
        return "skipped", "未配置 API key，跳过当前分镜参考图生成"

    generated = 0
    skipped_non_primary = 0
    failed: list[str] = []
    for character_ref in panel.character_refs:
        character = find_character(characters, character_ref.character_id)
        if not character:
            continue
        if character.reference_image:
            character_ref.reference_image = character.reference_image
            continue
        if not is_primary_character(character):
            character.reference_status = "skipped"
            character.reference_error = "非主要角色，跳过参考图生成"
            skipped_non_primary += 1
            continue
        try:
            set_progress(request_id, "asset_reference_images", f"正在为 {panel.panel_id} 生成主要角色参考图 {character.character_id}")
            character.reference_image = generate_image_from_text(settings, openai_post_json, character_reference_prompt(character, style))
            character.reference_status = "generated"
            character.reference_error = ""
            character_ref.reference_image = character.reference_image
            generated += 1
        except RuntimeError as exc:
            character.reference_status = "failed"
            character.reference_error = short_text(str(exc), 220)
            failed.append(character.character_id)

    if panel.location_ref:
        location = find_location(locations, panel.location_ref.location_id)
    else:
        location = None
    if location and not location.reference_image:
        try:
            set_progress(request_id, "asset_reference_images", f"正在为 {panel.panel_id} 生成地点参考图 {location.location_id}")
            location.reference_image = generate_image_from_text(settings, openai_post_json, location_reference_prompt(location, style))
            location.reference_status = "generated"
            location.reference_error = ""
            generated += 1
        except RuntimeError as exc:
            location.reference_status = "failed"
            location.reference_error = short_text(str(exc), 220)
            failed.append(location.location_id)
    sync_panel_reference_images(panel, characters, locations)

    if generated:
        suffix_parts = []
        if failed:
            suffix_parts.append(f"失败 {'、'.join(failed)}")
        if skipped_non_primary:
            suffix_parts.append(f"跳过非主要角色 {skipped_non_primary} 个")
        suffix = "，" + "，".join(suffix_parts) if suffix_parts else ""
        return "done", f"{panel.panel_id} 已按需生成 {generated} 张参考图{suffix}"
    if skipped_non_primary:
        return "skipped", f"{panel.panel_id} 跳过非主要角色参考图 {skipped_non_primary} 个"
    if failed:
        return "skipped", f"{panel.panel_id} 参考图生成失败：{'、'.join(failed)}"
    return "skipped", f"{panel.panel_id} 参考图已复用或无须生成"


def panel_reference_images(panel: PanelUnit) -> list[str]:
    images = []
    for character_ref in panel.character_refs:
        if character_ref.reference_image:
            images.append(character_ref.reference_image)
    if panel.location_ref and panel.location_ref.reference_image:
        images.append(panel.location_ref.reference_image)
    return images


def panel_text_instruction(panel: PanelUnit) -> str:
    if not panel.display_texts:
        return "本分镜没有必须画入的文字。"
    rendered_texts = "；".join(
        f"{item.placement_hint}「{item.speaker + '：' if item.speaker else ''}{item.text}」"
        for item in panel.display_texts
    )
    return f"必须画入这些漫画文字：{rendered_texts}。"


def build_panel_image_prompt(settings: Any, panel: PanelUnit, style: str) -> str:
    prompt = (
        f"生成一张竖向连续漫画分镜图，画幅 3:4。风格：{style}。"
        f"{panel_text_instruction(panel)}"
        f"{panel.image_prompt}。如果提供了参考图，必须严格参考角色脸型、五官、发型、体型、服装和地点布局。"
        "对白使用对话气泡，旁白使用旁白框，音效字使用漫画音效字。"
        "文字要清晰、完整、不要遮挡人物脸部和关键动作。"
    )
    if settings.image_prompt_max_chars > 0 and len(prompt) > settings.image_prompt_max_chars:
        prompt = prompt[: settings.image_prompt_max_chars] + "。"
    return prompt


def wrap_text(text: str, max_chars: int = 9) -> list[str]:
    compact = re.sub(r"\s+", "", text)
    if not compact:
        return []
    return [compact[index : index + max_chars] for index in range(0, len(compact), max_chars)][:4]


def speech_bubble_svg(item: Any, index: int) -> str:
    positions = [
        (450, 86, 290, 150),
        (34, 792, 270, 132),
        (266, 604, 330, 136),
    ]
    x, y, width, height = positions[index % len(positions)]
    text = f"{item.speaker}：{item.text}" if item.speaker else item.text
    lines = wrap_text(text, 9)
    if not lines:
        return ""
    line_height = 30
    start_y = y + (height - len(lines) * line_height) / 2 + 24
    text_lines = "\n".join(
        f'<text x="{x + width / 2}" y="{start_y + line_index * line_height:.0f}" text-anchor="middle" font-size="24" font-weight="700" fill="#111">{html.escape(line)}</text>'
        for line_index, line in enumerate(lines)
    )
    tail_x = x + width * (0.42 if index == 0 else 0.58)
    tail_y = y + height - 8
    return f"""
<g>
  <ellipse cx="{x + width / 2}" cy="{y + height / 2}" rx="{width / 2}" ry="{height / 2}" fill="#fff" stroke="#1f1f1f" stroke-width="4"/>
  <path d="M {tail_x:.0f} {tail_y:.0f} L {tail_x + 34:.0f} {tail_y + 78:.0f} L {tail_x + 74:.0f} {tail_y + 12:.0f} Z" fill="#fff" stroke="#1f1f1f" stroke-width="4" stroke-linejoin="round"/>
  {text_lines}
</g>"""


def sfx_svg(item: Any, index: int) -> str:
    positions = [(96, 178), (590, 528), (128, 702)]
    x, y = positions[index % len(positions)]
    return f"""
<text x="{x}" y="{y}" font-size="62" font-weight="900" fill="#fff" stroke="#111" stroke-width="5" paint-order="stroke" transform="rotate(-10 {x} {y})">{html.escape(item.text)}</text>"""


def compose_panel_with_text(image_url: str, panel: PanelUnit) -> str:
    if not panel.display_texts:
        return image_url

    overlays = []
    for index, item in enumerate(panel.display_texts[:3]):
        if item.text_type == "sfx":
            overlays.append(sfx_svg(item, index))
        else:
            overlays.append(speech_bubble_svg(item, index))

    overlay_svg = "\n".join(part for part in overlays if part)
    if not overlay_svg:
        return image_url

    safe_image = html.escape(image_url, quote=True)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="810" height="1074" viewBox="0 0 810 1074">
<image href="{safe_image}" x="0" y="0" width="810" height="1074" preserveAspectRatio="xMidYMid slice"/>
{overlay_svg}
</svg>"""
    return "data:image/svg+xml;charset=utf-8," + quote(svg)


def generate_panel_image(
    settings: Any,
    openai_post_json: Callable[..., dict[str, Any]],
    panel: PanelUnit,
    style: str,
) -> str:
    prompt = build_panel_image_prompt(settings, panel, style)
    references = panel_reference_images(panel)
    image_url: str
    if references:
        try:
            image_url = generate_image_with_references(settings, prompt, references)
        except RuntimeError:
            image_url = generate_image_from_text(settings, openai_post_json, prompt)
    else:
        image_url = generate_image_from_text(settings, openai_post_json, prompt)
    return compose_panel_with_text(image_url, panel)
