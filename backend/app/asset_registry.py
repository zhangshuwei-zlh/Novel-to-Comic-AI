from __future__ import annotations

import re

from .schemas import (
    CharacterAsset,
    CharacterRef,
    LocationAsset,
    LocationRef,
    PanelUnit,
    SceneAssetSnapshot,
    SceneCharacterState,
    SceneLocationState,
    SceneUnit,
)


PROP_WORDS = ("怀表", "手机", "钥匙", "信", "刀", "剑", "书", "伞", "手枪", "项链")
INJURY_WORDS = ("受伤", "流血", "擦伤", "伤口", "绷带", "虚弱")
HAIR_WORDS = ("长发", "短发", "扎起", "披散", "湿发", "白发", "黑发", "金发")
CLOTHING_WORDS = ("连衣裙", "外套", "校服", "衬衫", "长裙", "西装", "风衣", "斗篷", "睡衣")
TIME_WORDS = ("清晨", "白天", "傍晚", "黄昏", "日落", "晚上", "夜晚", "夜里", "夜色", "深夜", "凌晨", "次日", "第二天")
LIGHTING_WORDS = ("暖光", "冷光", "灯光", "街灯", "昏暗", "明亮", "熄灭", "霓虹")
WEATHER_WORDS = ("下雨", "下起了雨", "雨不是很大", "雨夜", "暴雨", "雨", "雪", "雾", "晴", "阴天")
INTERACTION_WORDS = ("说", "问", "喊", "看着", "盯着", "递", "接过", "抱", "拉", "推", "扶", "对视", "回头")
TEXT_SAFE_AREAS = ("右上角", "左下角", "画面上方留白处")
SCREEN_SOURCE_WORDS = ("广告屏", "广告牌", "屏幕", "手机", "短信", "消息", "通知", "电量", "系统", "电视", "广播", "招牌", "公告", "弹窗")


def compact_context(text: str, max_len: int = 120) -> str:
    compact = re.sub(r"\s+", "", text)
    return compact[:max_len] + ("..." if len(compact) > max_len else "")


def first_matching_word(text: str, words: tuple[str, ...], fallback: str = "不明确") -> str:
    return next((word for word in words if word in text), fallback)


def infer_time_anchor(text: str, fallback: str = "不明确") -> str:
    compact = re.sub(r"\s+", "", text)
    explicit = re.search(r"(?:晚上|夜里|夜晚|深夜|凌晨)?[零一二两三四五六七八九十\d]{1,3}点(?:[零一二两三四五六七八九十\d]{1,3}分)?", compact)
    if explicit and any(word in explicit.group(0) for word in ("晚上", "夜里", "夜晚", "深夜", "十一", "十二", "23", "二十三")):
        return explicit.group(0)
    numeric = re.search(r"([01]?\d|2[0-3])[:：]\d{2}", compact)
    if numeric:
        hour = int(numeric.group(1))
        if hour >= 19 or hour <= 5:
            return f"夜晚{numeric.group(0)}"
    if any(word in compact for word in ("晚上", "夜里", "夜晚", "夜色", "深夜")):
        return "夜晚"
    if "凌晨" in compact:
        return "凌晨"
    if any(word in compact for word in ("黄昏", "傍晚", "日落", "夕阳")):
        return "傍晚"
    return first_matching_word(text, TIME_WORDS, fallback)


def infer_weather_anchor(text: str, fallback: str = "不明确") -> str:
    compact = re.sub(r"\s+", "", text)
    if any(word in compact for word in ("下起了雨", "下雨", "雨不是很大", "雨夜")):
        return "下雨"
    if "暴雨" in compact:
        return "暴雨"
    return first_matching_word(text, WEATHER_WORDS, fallback)


def infer_lighting_anchor(text: str, time: str, fallback: str = "不明确") -> str:
    compact = re.sub(r"\s+", "", text)
    if any(word in compact for word in ("街灯", "路灯", "霓虹", "车尾灯", "广告屏")):
        return "街灯、车尾灯和城市霓虹冷光"
    if any(word in time for word in ("夜", "晚上", "凌晨", "十一点", "23")):
        return "夜间低照度、城市灯光反射"
    return first_matching_word(text, LIGHTING_WORDS, fallback)


def environment_lock_text(time: str, lighting: str, weather: str) -> str:
    rules = []
    if any(word in time for word in ("夜", "晚上", "凌晨", "十一点", "十二点", "23")):
        rules.append("必须画成夜晚/深夜，不得画成黄昏、日落、傍晚、白天或夕阳")
    elif any(word in time for word in ("傍晚", "黄昏", "日落")):
        rules.append("必须画成傍晚/黄昏，不得画成白天正午或深夜")
    if any(word in weather for word in ("雨", "暴雨")):
        rules.append("必须有雨幕、湿润路面和水面反光")
    if lighting and lighting != "不明确":
        rules.append(f"光源保持为{lighting}")
    return "；".join(rules) + ("。" if rules else "")


def matching_words(text: str, words: tuple[str, ...]) -> list[str]:
    return [word for word in words if word in text]


def scene_contains_state_change(scene_text: str, character_name: str) -> bool:
    if character_name not in scene_text:
        return False
    local_text = character_context(scene_text, character_name)
    state_words = INJURY_WORDS + HAIR_WORDS + CLOTHING_WORDS + PROP_WORDS
    return any(word in local_text for word in state_words)


def character_context(scene_text: str, character_name: str, radius: int = 28) -> str:
    index = scene_text.find(character_name)
    if index < 0:
        return scene_text
    start = max(0, index - radius)
    end = min(len(scene_text), index + len(character_name) + radius)
    return scene_text[start:end]


def scene_character_names(scene_text: str, characters: list[CharacterAsset]) -> list[str]:
    names = [character.name for character in characters if character.name in scene_text]
    if names:
        return names
    return [characters[0].name] if characters else []


def scene_location(scene_text: str, locations: list[LocationAsset], previous: SceneLocationState | None) -> LocationAsset | None:
    for location in locations:
        if location.name in scene_text:
            return location
    if previous:
        return next((location for location in locations if location.location_id == previous.location_id), None)
    return locations[0] if locations else None


def build_character_state(
    scene: SceneUnit,
    character: CharacterAsset,
    previous_state: SceneCharacterState | None,
) -> SceneCharacterState:
    local_text = character_context(scene.scene_text, character.name)
    changed = previous_state is None or scene_contains_state_change(scene.scene_text, character.name)
    if previous_state and not changed:
        return SceneCharacterState(
            character_id=character.character_id,
            state_id=previous_state.state_id,
            name=character.name,
            appearance=previous_state.appearance,
            clothing=previous_state.clothing,
            hair=previous_state.hair,
            props=previous_state.props,
            emotion=previous_state.emotion,
            state_note="沿用上一场景角色状态",
            inherited_from=previous_state.state_id,
        )

    props = matching_words(local_text, PROP_WORDS)
    state_parts = []
    injuries = matching_words(local_text, INJURY_WORDS)
    if injuries:
        state_parts.append("伤势/身体状态：" + "、".join(injuries))
    if props:
        state_parts.append("携带/接触道具：" + "、".join(props))

    return SceneCharacterState(
        character_id=character.character_id,
        state_id=f"{character.character_id}_{scene.scene_id}",
        name=character.name,
        appearance=character.appearance,
        clothing=first_matching_word(local_text, CLOTHING_WORDS, previous_state.clothing if previous_state else "原文未明确"),
        hair=first_matching_word(local_text, HAIR_WORDS, previous_state.hair if previous_state else "原文未明确"),
        props=props or (previous_state.props if previous_state else []),
        emotion="依据当前分镜动作与表情生成",
        state_note="；".join(state_parts) or "本场景创建角色状态快照",
        inherited_from="" if previous_state is None else previous_state.state_id,
    )


def build_location_state(
    scene: SceneUnit,
    location: LocationAsset,
    previous_state: SceneLocationState | None,
) -> SceneLocationState:
    changed = previous_state is None or location.name in scene.scene_text or any(
        word in scene.scene_text for word in TIME_WORDS + LIGHTING_WORDS + WEATHER_WORDS
    )
    if previous_state and not changed:
        return SceneLocationState(
            location_id=previous_state.location_id,
            state_id=previous_state.state_id,
            name=previous_state.name,
            visual_anchor=previous_state.visual_anchor,
            layout_anchor=previous_state.layout_anchor,
            environment_anchor=previous_state.environment_anchor,
            time=previous_state.time,
            lighting=previous_state.lighting,
            weather=previous_state.weather,
            state_note="沿用上一场景地点状态",
            inherited_from=previous_state.state_id,
        )

    time = infer_time_anchor(scene.scene_text, previous_state.time if previous_state else "不明确")
    weather = infer_weather_anchor(scene.scene_text, previous_state.weather if previous_state else "不明确")
    lighting = infer_lighting_anchor(scene.scene_text, time, previous_state.lighting if previous_state else "不明确")
    scene_context = compact_context(scene.scene_text)
    environment_lock = environment_lock_text(time, lighting, weather)
    layout_anchor = (
        f"{location.name}的固定空间布局：{location.visual_anchor}。"
        f"本场景原文环境锚点：{scene_context}。"
        "允许镜头角度和景别变化，但必须保留同一地点的核心环境元素、前后左右空间关系和主要道具位置。"
    )
    environment_anchor = f"环境状态保持一致：时间={time}，光线={lighting}，天气={weather}。{environment_lock}"
    return SceneLocationState(
        location_id=location.location_id,
        state_id=f"{location.location_id}_{scene.scene_id}",
        name=location.name,
        visual_anchor=location.visual_anchor,
        layout_anchor=layout_anchor,
        environment_anchor=environment_anchor,
        time=time,
        lighting=lighting,
        weather=weather,
        state_note="本场景创建地点状态快照",
        inherited_from="" if previous_state is None else previous_state.state_id,
    )


def build_scene_asset_snapshots(
    scenes: list[SceneUnit],
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
) -> list[SceneAssetSnapshot]:
    snapshots: list[SceneAssetSnapshot] = []
    previous_character_states: dict[str, SceneCharacterState] = {}
    previous_location_state: SceneLocationState | None = None

    for scene in scenes:
        active_names = scene_character_names(scene.scene_text, characters)
        active_characters = [character for character in characters if character.name in active_names]
        character_states = []
        for character in active_characters:
            state = build_character_state(scene, character, previous_character_states.get(character.character_id))
            previous_character_states[character.character_id] = state
            character_states.append(state)

        active_location = scene_location(scene.scene_text, locations, previous_location_state)
        location_state = None
        if active_location:
            location_state = build_location_state(scene, active_location, previous_location_state)
            previous_location_state = location_state

        snapshots.append(
            SceneAssetSnapshot(
                scene_id=scene.scene_id,
                character_states=character_states,
                location_state=location_state,
            )
        )
    return snapshots


def short_action(text: str) -> str:
    compact = re.sub(r"\s+", "", text)
    return compact[:28] + ("..." if len(compact) > 28 else "")


def panel_needs_cast_completion(panel: PanelUnit) -> bool:
    story_text = f"{panel.panel_type}{panel.plot_content}{panel.original_text}"
    if any(item.text_type == "dialogue" for item in panel.display_texts):
        return True
    return any(word in story_text for word in INTERACTION_WORDS)


def panel_allows_empty_cast(panel: PanelUnit) -> bool:
    if panel.characters:
        return False
    source_text = (
        f"{panel.panel_type}{panel.shot_type}{panel.plot_content}{panel.original_text}"
        + "".join(f"{item.speaker}{item.placement_hint}{item.text}" for item in panel.display_texts)
    )
    has_person_dialogue = any(
        item.text_type in {"dialogue", "monologue"}
        and not any(word in f"{item.speaker}{item.placement_hint}{item.text}" for word in SCREEN_SOURCE_WORDS)
        for item in panel.display_texts
    )
    if has_person_dialogue:
        return False
    if any(word in source_text for word in SCREEN_SOURCE_WORDS + ("怀表", "指针", "手机", "电量", "门把", "钥匙", "字条")):
        return True
    return panel.panel_type == "环境交代"


def apply_asset_refs_to_panels(panels: list[PanelUnit], snapshots: list[SceneAssetSnapshot]) -> list[PanelUnit]:
    snapshots_by_scene = {snapshot.scene_id: snapshot for snapshot in snapshots}
    for panel in panels:
        snapshot = snapshots_by_scene.get(panel.scene_id)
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
                    name=state.name,
                    reference_image=state.reference_image or existing_ref.reference_image,
                    action=existing_ref.action or short_action(panel.plot_content),
                    expression=existing_ref.expression or "依据画面情绪生成",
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
                    name=state.name,
                    reference_image=state.reference_image,
                    action=short_action(panel.plot_content),
                    expression="依据画面情绪生成",
                )
            )
            used_state_ids.add(state.state_id)
        if not character_refs and snapshot.character_states and not panel_allows_empty_cast(panel):
            state = snapshot.character_states[0]
            character_refs.append(
                CharacterRef(
                    character_id=state.character_id,
                    state_id=state.state_id,
                    name=state.name,
                    reference_image=state.reference_image,
                    action=short_action(panel.plot_content),
                    expression="依据画面情绪生成",
                )
            )
            used_state_ids.add(state.state_id)
        if panel_needs_cast_completion(panel) and len(character_refs) < min(2, len(snapshot.character_states)):
            for state in snapshot.character_states[:4]:
                if state.state_id in used_state_ids:
                    continue
                character_refs.append(
                    CharacterRef(
                        character_id=state.character_id,
                        state_id=state.state_id,
                        name=state.name,
                        reference_image=state.reference_image,
                        action=short_action(panel.plot_content),
                        expression="依据画面情绪生成",
                    )
                )
                used_state_ids.add(state.state_id)
                if len(character_refs) >= min(4, len(snapshot.character_states)):
                    break
        panel.character_refs = character_refs
        if character_refs:
            panel.characters = [ref.name for ref in character_refs]

        if snapshot.location_state:
            existing_location_ref = panel.location_ref
            location_matches = (
                existing_location_ref
                and (
                    existing_location_ref.state_id == snapshot.location_state.state_id
                    or existing_location_ref.location_id == snapshot.location_state.location_id
                    or existing_location_ref.name == snapshot.location_state.name
                )
            )
            panel.location_ref = LocationRef(
                location_id=snapshot.location_state.location_id,
                state_id=snapshot.location_state.state_id,
                name=snapshot.location_state.name,
                reference_image=(
                    snapshot.location_state.reference_image
                    or (existing_location_ref.reference_image if location_matches and existing_location_ref else "")
                ),
            )
        enrich_panel_prompt(panel, snapshot)
    return panels


def display_text_prompt(panel: PanelUnit) -> str:
    if not panel.display_texts:
        return "文字叠加计划：本分镜无后期叠加文字，底图保持干净无字。"
    parts = []
    for index, item in enumerate(panel.display_texts[:3], start=1):
        speaker = f"{item.speaker}：" if item.speaker else ""
        safe_area = TEXT_SAFE_AREAS[(index - 1) % len(TEXT_SAFE_AREAS)]
        source_text = f"{item.speaker}{item.placement_hint}{item.text}"
        if item.text_type == "sfx":
            label = "音效字"
        elif any(word in source_text for word in SCREEN_SOURCE_WORDS):
            label = "屏幕/手机文字框"
        elif item.text_type == "narration":
            label = "旁白框"
        else:
            label = "对白气泡"
        parts.append(f"{index}. {label}，后期文字「{speaker}{item.text}」，建议预留{safe_area}，不要遮挡人物脸部和关键动作")
    return (
        "文字叠加计划：后端会在底图上叠加以下文字框，图片模型只需要预留干净空白区域，"
        "严禁直接绘制文字、气泡、旁白框、音效字。"
        + "；".join(parts)
        + "。"
    )


def enrich_panel_prompt(panel: PanelUnit, snapshot: SceneAssetSnapshot) -> None:
    states_by_id = {state.state_id: state for state in snapshot.character_states}
    states_by_character_id = {state.character_id: state for state in snapshot.character_states}
    selected_states = []
    for ref in panel.character_refs:
        state = states_by_id.get(ref.state_id) or states_by_character_id.get(ref.character_id)
        if state and state not in selected_states:
            selected_states.append(state)
    if not selected_states:
        selected_states = [] if panel_allows_empty_cast(panel) else snapshot.character_states[:1]

    character_state_text = "；".join(
        f"{state.name}[{state.state_id}] 外观:{state.appearance} 服装:{state.clothing} 发型:{state.hair} 道具:{'、'.join(state.props) or '无'}"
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
        f"{panel.image_prompt} {people_text}资产引用：{character_state_text or '无明确角色资产'}。"
        f"{location_text} {display_text_prompt(panel)}"
    )
