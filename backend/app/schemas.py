from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    novel_text: str = Field(min_length=1)
    style: str = "国漫电影感"
    chapter_title: str | None = None
    request_id: str | None = None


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
    reference_image: str = ""
    reference_status: Literal["pending", "generated", "failed", "skipped"] = "pending"
    reference_error: str = ""


class LocationAsset(BaseModel):
    location_id: str
    name: str
    visual_anchor: str
    mutable_factors: list[str]
    reference_image: str = ""
    reference_status: Literal["pending", "generated", "failed", "skipped"] = "pending"
    reference_error: str = ""


class SceneUnit(BaseModel):
    scene_id: str
    scene_text: str
    summary: str


class DisplayText(BaseModel):
    text: str
    text_type: Literal["dialogue", "monologue", "narration", "emotion", "sfx"]
    speaker: str = ""
    placement_hint: str


class CharacterRef(BaseModel):
    character_id: str
    state_id: str
    name: str
    reference_image: str = ""
    action: str = ""
    expression: str = ""


class LocationRef(BaseModel):
    location_id: str
    state_id: str
    name: str
    reference_image: str = ""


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
    character_refs: list[CharacterRef] = Field(default_factory=list)
    location_ref: LocationRef | None = None
    image_status: Literal["pending", "generated", "failed", "skipped"] = "pending"
    image_error: str = ""


class SceneCharacterState(BaseModel):
    character_id: str
    state_id: str
    name: str
    appearance: str
    clothing: str = "沿用基础服装或原文未明确"
    hair: str = "沿用基础发型或原文未明确"
    props: list[str] = Field(default_factory=list)
    emotion: str = "不明确"
    state_note: str = ""
    inherited_from: str = ""
    reference_image: str = ""
    reference_status: Literal["pending", "generated", "failed", "skipped"] = "pending"
    reference_error: str = ""


class SceneLocationState(BaseModel):
    location_id: str
    state_id: str
    name: str
    visual_anchor: str
    layout_anchor: str = ""
    environment_anchor: str = ""
    time: str = "不明确"
    lighting: str = "不明确"
    weather: str = "不明确"
    state_note: str = ""
    inherited_from: str = ""
    reference_image: str = ""
    reference_status: Literal["pending", "generated", "failed", "skipped"] = "pending"
    reference_error: str = ""


class SceneAssetSnapshot(BaseModel):
    scene_id: str
    character_states: list[SceneCharacterState]
    location_state: SceneLocationState | None = None


class ComicPage(BaseModel):
    page_id: str
    page_size: str
    panels: list[PanelUnit]


class GenerateResponse(BaseModel):
    request_id: str
    generated_at: str
    title: str
    skipped_safety_check: bool
    pipeline: list[PipelineStep]
    cleaned_text: str
    resolved_text: str
    characters: list[CharacterAsset]
    locations: list[LocationAsset]
    scenes: list[SceneUnit]
    scene_asset_snapshots: list[SceneAssetSnapshot]
    panels: list[PanelUnit]
    pages: list[ComicPage]


class ResultSummary(BaseModel):
    request_id: str
    generated_at: str
    title: str
    panel_count: int
    generated_count: int
    failed_count: int
    skipped_count: int


class JobProgress(BaseModel):
    request_id: str
    status: Literal["running", "done", "failed"]
    stage_key: str
    stage_name: str
    detail: str
    started_at: str
    updated_at: str
    finished_at: str | None = None
    elapsed_seconds: float
