from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    novel_text: str = Field(min_length=1)
    style: str = "国漫电影感"
    chapter_title: str | None = None
    request_id: str | None = None
    conversation_id: str | None = None
    conversation_title: str | None = None
    segment_index: int | None = None
    conversation_context: str = ""
    defer_image_generation: bool = False
    require_asset_review: bool = True
    asset_review_decisions: dict[str, Any] = Field(default_factory=dict)
    asset_review_source_assets: dict[str, Any] = Field(default_factory=dict)
    text_render_mode: Literal["model_direct"] = "model_direct"


class ContinueImagesRequest(BaseModel):
    text_render_mode: Literal["model_direct"] | None = None


class AssetReviewRequest(BaseModel):
    decisions: dict[str, Any] = Field(default_factory=dict)
    text_render_mode: Literal["model_direct"] | None = None


class AssetImageRequest(BaseModel):
    asset_type: Literal["character", "location"]
    asset_id: str
    variant: Literal["full_body", "base"] = "base"
    form_id: str = ""
    variant_id: str = ""
    force_regenerate: bool = False


class PipelineStep(BaseModel):
    key: str
    name: str
    status: Literal["running", "done", "skipped"]
    detail: str


class NodeTrace(BaseModel):
    key: str
    name: str
    node_type: Literal["local", "llm", "image"]
    status: Literal["running", "done", "skipped"]
    detail: str
    prompt: str = ""
    result: Any = None


class CharacterVisualVariant(BaseModel):
    variant_id: str = "V001"
    outfit: str = ""
    hairstyle: str = ""
    source_text: str = ""
    temporary: bool = False
    based_on_variant_id: str = ""
    reference_image: str = ""
    reference_prompt: str = ""
    reference_status: Literal["pending", "generated", "failed", "skipped"] = "pending"
    reference_error: str = ""


class CharacterForm(BaseModel):
    form_id: str = "F001"
    form_name: str = "基础形态"
    form_type: str = ""
    gender: str = ""
    age_appearance: str = ""
    hair: str = ""
    facial_features: str = ""
    body_type: str = ""
    height: str = ""
    clothing: str = ""
    source_text: str = ""
    reference_image: str = ""
    reference_prompt: str = ""
    reference_status: Literal["pending", "generated", "failed", "skipped"] = "pending"
    reference_error: str = ""
    visual_variants: list[CharacterVisualVariant] = Field(default_factory=list)


class CharacterAsset(BaseModel):
    character_id: str
    name: str
    aliases: list[str] = Field(default_factory=list)
    role_type: str
    needs_reference_image: bool = False
    reference_reason: str = ""
    gender: str = ""
    hair: str = ""
    facial_features: str = ""
    body_type: str = ""
    height: str = ""
    clothing: str = ""
    appearance: str
    reference_image: str = ""
    reference_prompt: str = ""
    reference_status: Literal["pending", "generated", "failed", "skipped"] = "pending"
    reference_error: str = ""
    forms: list[CharacterForm] = Field(default_factory=list)


class LocationAsset(BaseModel):
    location_id: str
    name: str
    visual_anchor: str
    stable_elements: list[str] = Field(default_factory=list)
    source_text: str = ""
    location_hierarchy: str = ""
    reference_image: str = ""
    reference_prompt: str = ""
    reference_status: Literal["pending", "generated", "failed", "skipped"] = "pending"
    reference_error: str = ""


class ComicStoryBeat(BaseModel):
    beat_id: str
    source_text: str
    summary: str
    location_name: str = ""
    character_names: list[str] = Field(default_factory=list)
    visual_reason: str = ""
    suggested_panel_count: int = 2
    compressed_info: list["ComicCompressedInfo"] = Field(default_factory=list)
    character_states: list["StoryCharacterState"] = Field(default_factory=list)
    location_states: list["StoryLocationState"] = Field(default_factory=list)


class StoryCharacterState(BaseModel):
    name: str
    form_id: str = ""
    form_name: str = ""
    variant_id: str = ""
    hair: str = ""
    clothing: str = ""
    clothing_source_text: str = ""
    state_note: str = ""


class StoryLocationState(BaseModel):
    name: str
    current_state: str = ""
    source_text: str = ""


class ComicCompressedInfo(BaseModel):
    source_text: str
    caption: str
    reason: str = ""


class ComicSkipPlan(BaseModel):
    source_text: str
    reason: str = ""


class ComicStoryPlan(BaseModel):
    comic_logline: str
    adaptation_goal: str
    must_show_beats: list[ComicStoryBeat]
    skip_for_comic: list[ComicSkipPlan] = Field(default_factory=list)
    emotional_arc: list[str] = Field(default_factory=list)
    visual_continuity_notes: list[str] = Field(default_factory=list)


class BeatUnit(BaseModel):
    beat_id: str
    beat_text: str
    summary: str
    target_panel_count: int = 1
    beat_title: str = ""
    included_beat_ids: list[str] = Field(default_factory=list)
    beat_goal: str = ""
    location_name: str = ""
    supporting_location_names: list[str] = Field(default_factory=list)
    character_names: list[str] = Field(default_factory=list)
    emotional_tone: str = ""
    character_states: list[BeatCharacterState] = Field(default_factory=list)
    location_state: BeatLocationState | None = None


class DisplayText(BaseModel):
    text: str
    text_type: Literal["dialogue", "monologue", "narration", "sfx", "screen_text", "emotion"]
    speaker: str = ""
    placement_hint: str


class CharacterRef(BaseModel):
    character_id: str
    state_id: str
    form_id: str = ""
    form_name: str = ""
    variant_id: str = ""
    name: str
    reference_image: str = ""


class LocationRef(BaseModel):
    location_id: str
    state_id: str
    name: str
    reference_image: str = ""
    location_hierarchy: str = ""


class PanelUnit(BaseModel):
    panel_id: str
    beat_id: str
    covered_beat_ids: list[str] = Field(default_factory=list)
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
    text_render_mode: Literal["model_direct"] = "model_direct"


class BeatCharacterState(BaseModel):
    character_id: str
    state_id: str
    form_id: str = ""
    form_name: str = ""
    variant_id: str = ""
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


class BeatLocationState(BaseModel):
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


class BeatAssetSnapshot(BaseModel):
    beat_id: str
    character_states: list[BeatCharacterState]
    location_state: BeatLocationState | None = None


class ComicPage(BaseModel):
    page_id: str
    page_size: str
    panels: list[PanelUnit]


class GenerateResponse(BaseModel):
    request_id: str
    conversation_id: str = ""
    conversation_title: str = ""
    segment_index: int = 1
    generated_at: str
    updated_at: str = ""
    revision: int = 1
    title: str
    style: str = "国漫电影感"
    text_render_mode: Literal["model_direct"] = "model_direct"
    skipped_safety_check: bool
    awaiting_asset_confirmation: bool = False
    awaiting_image_confirmation: bool = False
    image_confirmation_reason: Literal["initial", "retry"] = "initial"
    image_confirmation_detail: str = ""
    pipeline: list[PipelineStep]
    node_traces: list[NodeTrace] = Field(default_factory=list)
    cleaned_text: str
    resolved_text: str
    characters: list[CharacterAsset]
    locations: list[LocationAsset]
    story_plan: ComicStoryPlan | None = None
    beats: list[BeatUnit]
    beat_asset_snapshots: list[BeatAssetSnapshot]
    panels: list[PanelUnit]
    pages: list[ComicPage]


class ResultSummary(BaseModel):
    request_id: str
    conversation_id: str = ""
    conversation_title: str = ""
    segment_index: int = 1
    generated_at: str
    updated_at: str = ""
    revision: int = 1
    title: str
    awaiting_image_confirmation: bool = False
    panel_count: int
    generated_count: int
    failed_count: int
    skipped_count: int


class ConversationMemory(BaseModel):
    conversation_id: str
    title: str
    created_at: str
    updated_at: str
    next_segment_index: int = 1
    result_ids: list[str] = Field(default_factory=list)
    story_so_far_summary: str = ""
    last_segment_brief: str = ""
    last_beat_state: str = ""


class ConversationAssetRegistry(BaseModel):
    conversation_id: str
    created_at: str
    updated_at: str
    next_character_index: int = 1
    next_location_index: int = 1
    characters: list[CharacterAsset] = Field(default_factory=list)
    locations: list[LocationAsset] = Field(default_factory=list)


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


class JobError(BaseModel):
    code: str = ""
    message: str = ""
    stage: str = ""
    retryable: bool = False


class ImageJobCounts(BaseModel):
    total: int = 0
    generated: int = 0
    failed: int = 0
    skipped: int = 0
    pending: int = 0


class ImageJobSnapshot(BaseModel):
    status: Literal["idle", "awaiting_confirmation", "running", "done", "failed", "skipped"]
    stage: str = ""
    message: str = ""
    retryable: bool = False
    counts: ImageJobCounts = Field(default_factory=ImageJobCounts)
    error: JobError | None = None


class JobSnapshot(BaseModel):
    job_id: str = ""
    result_id: str = ""
    kind: Literal["generate", "confirm_assets", "generate_asset_image", "continue_images", "legacy"] = "legacy"
    target_asset_key: str = ""
    result_revision: int = 0
    request_id: str
    lifecycle: Literal[
        "idle",
        "awaiting_asset_review",
        "planning",
        "awaiting_image_confirmation",
        "generating_asset_image",
        "generating_panels",
        "done",
        "failed",
    ]
    running: bool = False
    message: str = ""
    progress: JobProgress | None = None
    panel_image_job: ImageJobSnapshot = Field(default_factory=lambda: ImageJobSnapshot(status="idle"))
    asset_image_job: ImageJobSnapshot = Field(default_factory=lambda: ImageJobSnapshot(status="idle"))
    error: JobError | None = None
