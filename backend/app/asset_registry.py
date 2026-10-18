from __future__ import annotations

import re

from .schemas import (
    CharacterAsset,
    CharacterForm,
    CharacterRef,
    CharacterVisualVariant,
    ComicStoryBeat,
    LocationAsset,
    LocationRef,
    PanelUnit,
    BeatAssetSnapshot,
    BeatCharacterState,
    BeatLocationState,
    StoryCharacterState,
    StoryLocationState,
)


CLOTHING_WORDS = ("连衣裙", "外套", "校服", "衬衫", "长裙", "西装", "风衣", "斗篷", "睡衣")
PANEL_BACKEND_SNAPSHOT_HEADING = "【后端 beat 资产快照】"
PANEL_BEAT_PEOPLE_HEADING = "【beat 人物要求】"
PANEL_BEAT_CHARACTER_ASSETS_HEADING = "【beat 角色资产引用】"
PANEL_BEAT_LOCATION_HEADING = "【beat 地点状态】"


def form_visual_variants(form: CharacterForm) -> list[CharacterVisualVariant]:
    if not form.visual_variants:
        form.visual_variants = [
            CharacterVisualVariant(
                variant_id="V001",
                outfit=form.clothing,
                hairstyle=form.hair,
                source_text=form.source_text,
                reference_image=form.reference_image,
                reference_prompt=form.reference_prompt,
                reference_status=form.reference_status,
                reference_error=form.reference_error,
            )
        ]
    return form.visual_variants


def best_location_match(text: str, locations: list[LocationAsset]) -> LocationAsset | None:
    matches = [
        (text.find(location.name), len(location.name), location)
        for location in locations
        if location.name and location.name in text
    ]
    if not matches:
        return None
    return sorted(matches, key=lambda item: (-item[1], item[0]))[0][2]


def location_stable_elements_text(location: LocationAsset) -> str:
    elements = [item.strip() for item in location.stable_elements if item.strip()]
    if not elements:
        return ""
    return f"稳定内部元素：{'、'.join(elements[:12])}。"


def beat_location(beat: ComicStoryBeat, locations: list[LocationAsset], previous: BeatLocationState | None) -> LocationAsset | None:
    if beat.location_name:
        matched = next((location for location in locations if location.name == beat.location_name), None)
        if matched:
            return matched
    for state in beat.location_states:
        matched = next((location for location in locations if location.name == state.name), None)
        if matched:
            return matched
    context = f"{beat.source_text}{beat.summary}"
    matched_location = best_location_match(context, locations)
    if matched_location:
        return matched_location
    if previous:
        return next((location for location in locations if location.location_id == previous.location_id), None)
    return locations[0] if locations else None


def build_character_state_for_beat(
    beat: ComicStoryBeat,
    character: CharacterAsset,
    previous_state: BeatCharacterState | None,
    planned_state: StoryCharacterState | None = None,
) -> BeatCharacterState:
    forms = character.forms or []
    default_form = forms[0] if forms else None
    planned_form_id = planned_state.form_id.strip() if planned_state and planned_state.form_id.strip() else ""
    planned_form_name = planned_state.form_name.strip() if planned_state and planned_state.form_name.strip() else ""
    selected_form = None
    if forms:
        selected_form = next((form for form in forms if planned_form_id and form.form_id == planned_form_id), None)
        if not selected_form:
            selected_form = next((form for form in forms if planned_form_name and form.form_name == planned_form_name), None)
        if not selected_form and previous_state:
            selected_form = next((form for form in forms if form.form_id == previous_state.form_id), None)
        selected_form = selected_form or default_form
    form_id = selected_form.form_id if selected_form else (previous_state.form_id if previous_state else "F001")
    form_name = selected_form.form_name if selected_form else (previous_state.form_name if previous_state else "基础形态")
    selected_variant = None
    if selected_form:
        variants = form_visual_variants(selected_form)
        planned_variant_id = planned_state.variant_id.strip() if planned_state and planned_state.variant_id.strip() else ""
        if planned_variant_id:
            selected_variant = next((variant for variant in variants if variant.variant_id == planned_variant_id), None)
        if not selected_variant and previous_state and previous_state.form_id == form_id:
            selected_variant = next((variant for variant in variants if variant.variant_id == previous_state.variant_id), None)
        selected_variant = selected_variant or (variants[0] if variants else None)
    variant_id = selected_variant.variant_id if selected_variant else (previous_state.variant_id if previous_state else "V001")
    same_previous_form = bool(
        previous_state
        and (
            previous_state.form_id == form_id
            or (not previous_state.form_id and previous_state.form_name == form_name)
        )
    )
    planned_clothing = planned_state.clothing.strip() if planned_state and planned_state.clothing.strip() else ""
    planned_note = planned_state.state_note.strip() if planned_state and planned_state.state_note.strip() else ""
    if previous_state and not planned_state:
        return BeatCharacterState(
            character_id=character.character_id,
            state_id=previous_state.state_id,
            form_id=previous_state.form_id or form_id,
            form_name=previous_state.form_name or form_name,
            variant_id=previous_state.variant_id or variant_id,
            name=character.name,
            appearance=previous_state.appearance,
            clothing=previous_state.clothing,
            hair=previous_state.hair,
            props=previous_state.props,
            emotion=previous_state.emotion,
            state_note=previous_state.state_note or "沿用上一 beat 角色状态",
            inherited_from=previous_state.state_id,
        )

    state_parts = []
    clothing = (
        planned_clothing
        or (previous_state.clothing if same_previous_form and previous_state else "")
        or (selected_form.clothing if selected_form else "")
        or "原文未明确"
    )
    hair = (
        (selected_form.hair if selected_form else character.hair)
        or (previous_state.hair if same_previous_form and previous_state else "")
        or "原文未明确"
    )
    if planned_clothing and planned_state:
        state_parts.append(
            f"主线规划服装:{planned_clothing}"
            + (f"，依据:{planned_state.clothing_source_text}" if planned_state.clothing_source_text else "")
        )
    if planned_note and planned_note != "原文未明确":
        state_parts.append(f"主线规划状态:{planned_note}")
    stable_appearance_parts = [
        (selected_form.gender if selected_form else character.gender),
        (selected_form.age_appearance if selected_form else ""),
        (selected_form.facial_features if selected_form else character.facial_features),
        (selected_form.body_type if selected_form else character.body_type),
        (selected_form.height if selected_form else character.height),
    ]
    stable_appearance = "；".join(part for part in stable_appearance_parts if part)

    return BeatCharacterState(
        character_id=character.character_id,
        state_id=f"{character.character_id}_{beat.beat_id}",
        form_id=form_id,
        form_name=form_name,
        variant_id=variant_id,
        name=character.name,
        appearance=stable_appearance or "原文未明确",
        clothing=clothing,
        hair=hair,
        props=previous_state.props if previous_state else [],
        emotion="依据当前分镜动作与表情生成",
        state_note="；".join(state_parts) or (previous_state.state_note if previous_state else "原文未明确"),
        inherited_from="" if previous_state is None else previous_state.state_id,
    )


def build_location_state_for_beat(
    beat: ComicStoryBeat,
    location: LocationAsset,
    previous_state: BeatLocationState | None,
    planned_state: StoryLocationState | None = None,
) -> BeatLocationState:
    stable_elements_text = location_stable_elements_text(location)
    hierarchy_text = f"地点层级关系：{location.location_hierarchy}。" if location.location_hierarchy else ""
    if previous_state and not planned_state:
        return BeatLocationState(
            location_id=previous_state.location_id,
            state_id=previous_state.state_id,
            name=previous_state.name,
            visual_anchor=previous_state.visual_anchor,
            layout_anchor=previous_state.layout_anchor,
            environment_anchor=previous_state.environment_anchor,
            time=previous_state.time,
            lighting=previous_state.lighting,
            weather=previous_state.weather,
            state_note="沿用上一 beat 地点状态",
            inherited_from=previous_state.state_id,
        )

    planned_current_state = planned_state.current_state.strip() if planned_state else ""
    planned_source = planned_state.source_text.strip() if planned_state else ""
    current_state_note = planned_current_state or "当前 beat 创建地点状态快照"
    planned_state_text = ""
    if planned_current_state:
        planned_state_text = (
            f"当前剧情临时状态：{planned_current_state}。"
            "这是本 beat 的临时/当前状态，不改变地点基础参考图。"
        )
    planned_source_text = f"状态依据：{planned_source}。" if planned_source else ""
    context_text = beat.source_text or beat.summary
    layout_anchor = (
        f"{location.name}的固定空间布局：{location.visual_anchor}。"
        f"{stable_elements_text}"
        f"{hierarchy_text}"
        f"{planned_state_text}"
        f"{planned_source_text}"
        f"当前 beat 原文环境锚点：{context_text}。"
        "允许镜头角度和景别变化，但必须保留同一地点的核心环境元素、前后左右空间关系和主要道具位置。"
    )
    environment_anchor = (
        "环境状态保持一致：不额外推断时间、光线、天气；仅沿用 beat 中明确给出的地点临时状态。"
        f"{planned_state_text}"
        f"{hierarchy_text}"
        "如果当前镜头不满足触发条件，不要强行把额外环境画进封闭室内。"
    )
    return BeatLocationState(
        location_id=location.location_id,
        state_id=f"{location.location_id}_{beat.beat_id}",
        name=location.name,
        visual_anchor=location.visual_anchor,
        layout_anchor=layout_anchor,
        environment_anchor=environment_anchor,
        time=previous_state.time if previous_state else "不明确",
        lighting=previous_state.lighting if previous_state else "不明确",
        weather=previous_state.weather if previous_state else "不明确",
        state_note=f"主线规划地点状态：{current_state_note}" if planned_state else current_state_note,
        inherited_from="" if previous_state is None or previous_state.location_id != location.location_id else previous_state.state_id,
    )


def build_beat_asset_snapshots(
    beats: list[ComicStoryBeat],
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
) -> list[BeatAssetSnapshot]:
    snapshots: list[BeatAssetSnapshot] = []
    previous_character_states: dict[str, BeatCharacterState] = {}
    previous_location_state: BeatLocationState | None = None

    for beat in beats:
        planned_by_name = {state.name: state for state in beat.character_states}
        active_names = [state.name for state in beat.character_states] or beat.character_names
        active_characters = [character for character in characters if character.name in active_names]
        character_states = []
        for character in active_characters:
            state = build_character_state_for_beat(
                beat,
                character,
                previous_character_states.get(character.character_id),
                planned_by_name.get(character.name),
            )
            previous_character_states[character.character_id] = state
            character_states.append(state)

        active_location = beat_location(beat, locations, previous_location_state)
        planned_location_by_name = {state.name: state for state in beat.location_states}
        location_state = None
        if active_location:
            location_state = build_location_state_for_beat(
                beat,
                active_location,
                previous_location_state,
                planned_location_by_name.get(active_location.name),
            )
            previous_location_state = location_state

        snapshots.append(
            BeatAssetSnapshot(
                beat_id=beat.beat_id,
                character_states=character_states,
                location_state=location_state,
            )
        )
    return snapshots


def short_action(text: str) -> str:
    compact = re.sub(r"\s+", "", text)
    return compact[:28] + ("..." if len(compact) > 28 else "")


def location_asset_for_state(location_state: BeatLocationState, locations: list[LocationAsset]) -> LocationAsset | None:
    return next(
        (
            location
            for location in locations
            if location.location_id == location_state.location_id or location.name == location_state.name
        ),
        None,
    )


def strip_character_clothing_conflicts(prompt: str, states: list[BeatCharacterState]) -> str:
    cleaned = prompt
    for state in states:
        expected = (state.clothing or "").strip()
        if not state.name or not expected or expected in {"原文未明确", "沿用基础服装或原文未明确"}:
            continue
        wrong_clothes = [word for word in CLOTHING_WORDS if word != expected]
        if not wrong_clothes:
            continue
        wrong_group = "|".join(re.escape(word) for word in wrong_clothes)
        name = re.escape(state.name)
        expected_text = f"{state.name}穿{expected}"
        patterns = [
            rf"({name}[^。；;]{{0,120}}?)穿(?:着)?[^，。；;]{{0,8}}(?:{wrong_group})",
            rf"{name}为([^，。；;]{{0,24}}?)穿(?:着)?(?:{wrong_group})([^，。；;]{{0,24}}?)",
            rf"{name}([^，。；;]{{0,24}}?)穿(?:着)?(?:{wrong_group})([^，。；;]{{0,24}}?)",
            rf"{name}([^，。；;]{{0,24}}?)(?:{wrong_group})([^，。；;]{{0,24}}?)",
        ]
        cleaned = re.sub(patterns[0], rf"\1穿{expected}", cleaned)
        for pattern in patterns[1:]:
            cleaned = re.sub(pattern, expected_text, cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def location_ref_from_state(
    location_state: BeatLocationState,
    existing_location_ref: LocationRef | None,
    location_matches: bool,
    locations: list[LocationAsset],
) -> LocationRef:
    location_asset = location_asset_for_state(location_state, locations)
    return LocationRef(
        location_id=location_state.location_id,
        state_id=location_state.state_id,
        name=location_state.name,
        reference_image=(
            location_state.reference_image
            or (existing_location_ref.reference_image if location_matches and existing_location_ref else "")
        ),
        location_hierarchy=location_asset.location_hierarchy if location_asset else "",
    )


def apply_asset_refs_to_panels(
    panels: list[PanelUnit],
    snapshots: list[BeatAssetSnapshot],
    locations: list[LocationAsset] | None = None,
) -> list[PanelUnit]:
    location_assets = locations or []
    snapshots_by_beat = {snapshot.beat_id: snapshot for snapshot in snapshots}
    for panel in panels:
        snapshot = snapshots_by_beat.get(panel.beat_id)
        if not snapshot:
            continue

        state_by_name = {state.name: state for state in snapshot.character_states}
        state_by_id = {state.character_id: state for state in snapshot.character_states}
        state_by_state_id = {state.state_id: state for state in snapshot.character_states}
        character_refs = []
        for existing_ref in panel.character_refs:
            state = (
                state_by_state_id.get(existing_ref.state_id)
                or state_by_id.get(existing_ref.character_id)
                or state_by_name.get(existing_ref.name)
            )
            if not state:
                continue
            character_refs.append(
                CharacterRef(
                    character_id=state.character_id,
                    state_id=state.state_id,
                    form_id=state.form_id,
                    form_name=state.form_name,
                    variant_id=state.variant_id,
                    name=state.name,
                    reference_image=state.reference_image or existing_ref.reference_image,
                )
            )

        used_state_ids = {ref.state_id for ref in character_refs}
        for name in panel.characters:
            state = state_by_name.get(name)
            if not state or state.state_id in used_state_ids:
                continue
            character_refs.append(
                CharacterRef(
                    character_id=state.character_id,
                    state_id=state.state_id,
                    form_id=state.form_id,
                    form_name=state.form_name,
                    variant_id=state.variant_id,
                    name=state.name,
                    reference_image=state.reference_image,
                )
            )
            used_state_ids.add(state.state_id)
        panel.character_refs = character_refs
        if character_refs:
            panel.characters = [ref.name for ref in character_refs]
        referenced_states = [state_by_state_id.get(ref.state_id) for ref in panel.character_refs]
        panel.image_prompt = strip_character_clothing_conflicts(
            panel.image_prompt,
            [state for state in referenced_states if state],
        )

        if snapshot.location_state:
            effective_location_state = snapshot.location_state
            existing_location_ref = panel.location_ref
            location_matches = (
                existing_location_ref
                and (
                    existing_location_ref.state_id == effective_location_state.state_id
                    or existing_location_ref.location_id == effective_location_state.location_id
                    or existing_location_ref.name == effective_location_state.name
                )
            )
            panel.location_ref = location_ref_from_state(
                effective_location_state,
                existing_location_ref,
                bool(location_matches),
                location_assets,
            )
            panel.location = effective_location_state.name
            prompt_snapshot = BeatAssetSnapshot(
                beat_id=snapshot.beat_id,
                character_states=snapshot.character_states,
                location_state=effective_location_state,
            )
        else:
            prompt_snapshot = snapshot
        enrich_panel_prompt(panel, prompt_snapshot)
    return panels


def enrich_panel_prompt(panel: PanelUnit, snapshot: BeatAssetSnapshot) -> None:
    states_by_id = {state.state_id: state for state in snapshot.character_states}
    states_by_character_id = {state.character_id: state for state in snapshot.character_states}
    selected_states = []
    for ref in panel.character_refs:
        state = states_by_id.get(ref.state_id) or states_by_character_id.get(ref.character_id)
        if state and state not in selected_states:
            selected_states.append(state)

    character_state_text = "；".join(
        f"{state.name}[{state.state_id}/{state.form_id or 'F001'}:{state.form_name or '基础形态'}] 外观:{state.appearance} 服装:{state.clothing} 发型:{state.hair} 道具:{'、'.join(state.props) or '无'} 当前状态:{state.state_note or '原文未明确'}"
        for state in selected_states
    )
    if selected_states:
        people_names = "、".join(state.name for state in selected_states)
        if len(selected_states) == 1:
            people_text = f"画面人物要求：必须清楚出现 {people_names}。"
        else:
            people_text = (
                f"画面人物要求：必须同时清楚出现 {len(selected_states)} 个可识别人物：{people_names}；"
                "不要漏人，不要只画成单人，不要新增未列出的主要人物。"
            )
    else:
        people_text = "画面人物要求：本格无明确角色，可用环境空镜。"
    location_state = snapshot.location_state
    location_text = ""
    if location_state:
        location_text = (
            f"地点[{location_state.state_id}] {location_state.name}，视觉锚点:{location_state.visual_anchor}，"
            f"布局锚点:{location_state.layout_anchor or location_state.visual_anchor}，"
            f"环境锚点:{location_state.environment_anchor or '沿用当前地点环境'}，"
            f"时间:{location_state.time}，光线:{location_state.lighting}，天气:{location_state.weather}。"
            "镜头可以变化，但不得改变地点核心布局和环境连续性。"
        )
    panel.image_prompt = (
        f"{panel.image_prompt}\n\n"
        f"{PANEL_BACKEND_SNAPSHOT_HEADING}\n"
        f"{PANEL_BEAT_PEOPLE_HEADING}\n"
        f"{people_text}\n"
        f"{PANEL_BEAT_CHARACTER_ASSETS_HEADING}\n"
        f"资产引用：{character_state_text or '无明确角色资产'}。\n"
        f"{PANEL_BEAT_LOCATION_HEADING}\n"
        f"{location_text or '无'}"
    )
