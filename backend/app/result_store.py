from __future__ import annotations

import base64
import re
import shutil
from pathlib import Path
from threading import Lock
from urllib.parse import unquote_to_bytes

import httpx

from .schemas import ComicPage, GenerateResponse, PanelUnit, ResultSummary


ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "data" / "results"
RESULT_ASSETS_DIR = ROOT_DIR / "data" / "result_assets"
RESULT_ASSETS_ROUTE = "/api/result-assets"
STORE_LOCK = Lock()
REMOTE_IMAGE_PATTERN = re.compile(r'href="(https?://[^"]+)"')


def safe_request_id(request_id: str) -> str:
    return "".join(character for character in request_id if character.isalnum() or character in {"-", "_"})[:80]


def result_path(request_id: str) -> Path:
    safe_id = safe_request_id(request_id)
    if not safe_id:
        safe_id = "unknown"
    return RESULTS_DIR / f"{safe_id}.json"


def result_assets_path(request_id: str) -> Path:
    safe_id = safe_request_id(request_id)
    if not safe_id:
        safe_id = "unknown"
    return RESULT_ASSETS_DIR / safe_id


def result_summary(result: GenerateResponse) -> ResultSummary:
    generated_count = sum(1 for panel in result.panels if panel.image_status == "generated")
    failed_count = sum(1 for panel in result.panels if panel.image_status == "failed")
    skipped_count = sum(1 for panel in result.panels if panel.image_status == "skipped")
    return ResultSummary(
        request_id=result.request_id,
        generated_at=result.generated_at,
        title=result.title,
        panel_count=len(result.panels),
        generated_count=generated_count,
        failed_count=failed_count,
        skipped_count=skipped_count,
    )


def image_extension(header: str) -> str:
    if "image/jpeg" in header:
        return "jpg"
    if "image/webp" in header:
        return "webp"
    if "image/svg+xml" in header:
        return "svg"
    return "png"


def externalize_data_url(value: str, request_id: str, stem: str) -> str:
    if not value.startswith("data:image/") or "," not in value:
        return value

    header, payload = value.split(",", 1)
    extension = image_extension(header)
    assets_dir = result_assets_path(request_id)
    assets_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{stem}.{extension}"
    path = assets_dir / filename

    try:
        if ";base64" in header:
            data = base64.b64decode(payload)
        else:
            data = unquote_to_bytes(payload)
        path.write_bytes(data)
    except Exception:
        return value

    return f"{RESULT_ASSETS_ROUTE}/{safe_request_id(request_id)}/{filename}"


def remote_image_data_url(url: str) -> str:
    try:
        with httpx.Client(trust_env=False, timeout=30, headers={"User-Agent": "curl/8.0"}) as client:
            response = client.get(url)
            response.raise_for_status()
            media_type = response.headers.get("content-type", "image/png").split(";", 1)[0] or "image/png"
            encoded = base64.b64encode(response.content).decode("ascii")
            return f"data:{media_type};base64,{encoded}"
    except (httpx.HTTPStatusError, httpx.RequestError):
        return url


def inline_svg_remote_images(svg_text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        return f'href="{remote_image_data_url(match.group(1))}"'

    return REMOTE_IMAGE_PATTERN.sub(replace, svg_text)


def repair_encoded_svg_assets(request_id: str) -> None:
    assets_dir = result_assets_path(request_id)
    if not assets_dir.exists():
        return
    for path in assets_dir.glob("*.svg"):
        try:
            raw = path.read_bytes()
            if raw.startswith(b"%3Csvg") or raw.startswith(b"%3csvg"):
                raw = unquote_to_bytes(raw.decode("utf-8"))
            text = raw.decode("utf-8")
            repaired = inline_svg_remote_images(text)
            if repaired != text or raw != path.read_bytes():
                path.write_text(repaired, encoding="utf-8")
        except Exception:
            continue


def externalize_panel_images(panel: PanelUnit, request_id: str, prefix: str) -> None:
    panel.image_url = externalize_data_url(panel.image_url, request_id, f"{prefix}-image")
    for index, character_ref in enumerate(panel.character_refs, start=1):
        character_ref.reference_image = externalize_data_url(
            character_ref.reference_image,
            request_id,
            f"{prefix}-character-ref-{index}",
        )
    if panel.location_ref:
        panel.location_ref.reference_image = externalize_data_url(
            panel.location_ref.reference_image,
            request_id,
            f"{prefix}-location-ref",
        )


def externalize_result_images(result: GenerateResponse) -> GenerateResponse:
    stored = result.model_copy(deep=True)
    request_id = stored.request_id

    for character in stored.characters:
        character.reference_image = externalize_data_url(
            character.reference_image,
            request_id,
            f"character-{character.character_id}",
        )
    for location in stored.locations:
        location.reference_image = externalize_data_url(
            location.reference_image,
            request_id,
            f"location-{location.location_id}",
        )
    for snapshot in stored.scene_asset_snapshots:
        for state in snapshot.character_states:
            state.reference_image = externalize_data_url(
                state.reference_image,
                request_id,
                f"scene-{snapshot.scene_id}-character-{state.character_id}-{state.state_id}",
            )
        if snapshot.location_state:
            snapshot.location_state.reference_image = externalize_data_url(
                snapshot.location_state.reference_image,
                request_id,
                f"scene-{snapshot.scene_id}-location-{snapshot.location_state.location_id}-{snapshot.location_state.state_id}",
            )
    for panel in stored.panels:
        externalize_panel_images(panel, request_id, f"panel-{panel.panel_id}")
    stored.pages = [
        ComicPage(
            page_id=f"PAGE-{page_index + 1:03d}",
            page_size="810x1074",
            panels=stored.panels[start : start + 4],
        )
        for page_index, start in enumerate(range(0, len(stored.panels), 4))
    ]
    return stored


def save_result_to_disk(result: GenerateResponse) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = result_path(result.request_id)
    tmp_path = path.with_suffix(".tmp")
    stored = externalize_result_images(result)
    payload = stored.model_dump_json()
    with STORE_LOCK:
        tmp_path.write_text(payload, encoding="utf-8")
        tmp_path.replace(path)


def load_result_from_disk(request_id: str) -> GenerateResponse | None:
    path = result_path(request_id)
    if not path.exists():
        return None
    repair_encoded_svg_assets(request_id)
    try:
        raw = path.read_text(encoding="utf-8")
        result = GenerateResponse.model_validate_json(raw)
    except Exception:
        return None
    stored = externalize_result_images(result)
    if "data:image/" in raw:
        try:
            path.write_text(stored.model_dump_json(), encoding="utf-8")
        except Exception:
            pass
    return stored


def list_saved_results(limit: int = 30) -> list[ResultSummary]:
    if not RESULTS_DIR.exists():
        return []

    summaries: list[ResultSummary] = []
    paths = sorted(RESULTS_DIR.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    for path in paths:
        if len(summaries) >= limit:
            break
        try:
            result = GenerateResponse.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        summaries.append(result_summary(result))
    return summaries


def delete_saved_result(request_id: str) -> bool:
    deleted = False
    path = result_path(request_id)
    assets_path = result_assets_path(request_id)
    with STORE_LOCK:
        if path.exists():
            path.unlink()
            deleted = True
        if assets_path.exists():
            shutil.rmtree(assets_path)
            deleted = True
    return deleted
