from __future__ import annotations

import re

from .schemas import (
    CharacterAsset,
    CharacterForm,
    CharacterVisualVariant,
    ComicStoryBeat,
    ComicStoryPlan,
    LocationAsset,
    BeatAssetSnapshot,
    BeatLocationState,
)

# 通用辅助函数
HAIR_PART_KEYS = ("头发形态", "发色", "头部装饰")

def compact_visual_value(value: str) -> str:
    return re.sub(r"[\s；;，,。.!！、：:（）()《》\"'“”\-_/]+", "", value or "").strip().lower()


def visual_value_is_inherited(value: str) -> bool:
    compact = compact_visual_value(value)
    return not compact or compact.startswith("沿用") or compact in {"无变化", "保持不变", "同上一视觉版本"}


def parse_hair_parts(value: str) -> dict[str, str]:
    parts = {key: "" for key in HAIR_PART_KEYS}
    raw = (value or "").strip()
    if not raw:
        return parts
    found_structured = False
    for fragment in re.split(r"[；;\n]+", raw):
        match = re.match(r"\s*(头发形态|发色|头部装饰)\s*[：:]\s*(.*?)\s*$", fragment)
        if not match:
            continue
        parts[match.group(1)] = match.group(2).strip()
        found_structured = True
    if not found_structured:
        parts["头发形态"] = raw
    return parts


def format_hair_parts(parts: dict[str, str], fallback: str = "") -> str:
    return "；".join(f"{key}:{parts.get(key, '').strip() or fallback}" for key in HAIR_PART_KEYS)


def changed_reference_value(value: str, base_value: str, reference_mode: bool) -> str:
    if not reference_mode:
        return value
    if visual_value_is_inherited(value) or compact_visual_value(value) == compact_visual_value(base_value):
        return "沿用参考图"
    return value


def changed_visual_value(value: str, base_value: str, reference_mode: bool) -> str:
    if not reference_mode:
        return value
    if not value:
        return ""
    if compact_visual_value(value) == compact_visual_value(base_value):
        return ""
    return value


def changed_hair_parts(value: str, base_value: str, reference_mode: bool) -> dict[str, str]:
    current_parts = parse_hair_parts(value)
    base_parts = parse_hair_parts(base_value)
    if not reference_mode:
        return current_parts
    return {
        key: changed_reference_value(current_parts.get(key, ""), base_parts.get(key, ""), True)
        for key in HAIR_PART_KEYS
    }



# 0. LLM 节点通用提示词

def llm_node_system_prompt(node_name: str) -> str:
    return (
        f"你是灵漫AI漫画生成管线的{node_name}。"
        "只输出严格 JSON，不要 Markdown，不要代码块，不要解释说明，不要输出无关字段。"
    )



def conversation_memory_prompt_block(conversation_context: str) -> str:
    context = conversation_context.strip()
    return context or "无"



# 1. 指代消解节点

def resolve_text_user_prompt(cleaned_text: str, conversation_context: str = "") -> str:
    return f"""
你是小说模糊人物指代替换器，负责通读并理解小说文本，将文中的模糊人物指代替换为明确的角色姓名。

替换规则：
1. 只处理人物相关的模糊指代，例如：他、她、他们、她们、对方、那人、那男人、那女人、少年、少女、青年、男人、女人等。
2. 先通读整篇小说，识别所有主要角色、角色姓名、别名、身份称呼和上下文关系，建立角色映射后再进行全文替换，不要只按文本顺序逐句判断；如果角色姓名在后文才出现，但前文的模糊指代能够根据全文明确指向该角色，也要回溯替换。
3. 只替换能够明确判断的指代，如果无法确定指向谁，保留原文，不要强行替换。例如：原文：那人站在门外，没有说话；替换后：那人站在门外，没有说话。原因：无法明确判断“那人”具体是谁时，不要强行替换。
4. 如果同一角色有别名或称呼，优先使用角色正式姓名。例如：“小雌性”“少女”“她”如果根据全文可确定都是陆梦瑶，则替换为“陆梦瑶”。
5. 对白内容是指角色说出口的话，对白内容的人物模糊指代不要改变，对白内容的姓名也不要改变，全部都不要改变，严格按照原文。例如：原文：陆梦瑶攥了攥拳：“这个东西是谁的啊，难道是他的吗，这小李真有心啊。”替换后：陆梦瑶攥了攥拳：“这个东西是谁的啊，难道是他的吗，这小李真有心啊。”
6. 不要改写剧情，不要新增内容，不要总结，不要调整情节顺序。
7. 如果提供了连续对话记忆，只能用于辅助判断本段文本里的指代和连续称呼；不要把记忆中但本段未出现的剧情写进 resolved_text。
8. 本节点只做指代消解，不做情色化改写。不要新增、扩写、强化任何色情化、擦边、身体凝视或走光暗示描写；原文已有内容只允许因指代替换保持原意，不要美化、放大或改写成更暧昧的表达。

连续对话记忆：
{conversation_memory_prompt_block(conversation_context)}

小说文本：{cleaned_text}

输出要求：
1. 只输出严格 JSON，不要 Markdown，不要代码块，不要解释说明，不要输出无关字段。
2. 输出格式：
{{
  "resolved_text": "替换模糊指代后的小说正文",
  "unresolved_mentions": [
    {{
      "mention": "无法确定的原文指代",
      "reason": "无法确定原因"
    }}
  ]
}}
""".strip()



# 2. 基础资产识别节点

def assets_user_prompt(resolved_text: str, conversation_context: str = "") -> str:
    return f"""
你是小说全章资产识别器，请从小说文本中分别识别角色资产和地点资产，只识别正文中真实出现、对后续漫画分镜规划或连续性有作用的基础资产。

输出要求：
1. 只输出严格 JSON，不要 Markdown，不要代码块，不要解释说明，不要输出无关字段。
2. 输出格式：
{{
  "characters": [
    {{
      "name": "角色名",
      "aliases": ["正文中明确指向同一角色的别名/称呼，没有则空数组"],
      "role_type": "主要角色/剧情角色/配角",
      "gender": "角色身份性别；只有所有形态都共同成立或正文明确为角色身份时填写，没有则留空",
      "forms": [
        {{
          "form_id": "留空；稳定形态ID由后端资产库匹配后分配，资产识别节点不要自行生成或沿用",
          "form_name": "形态名，例如龙形/人形/幼年形态",
          "form_type": "human_like/non_human_creature/other/unknown",
          "gender": "当前形态性别，没有正文依据则留空",
          "age_appearance": "当前形态年龄感，没有正文依据则留空",
          "facial_features": "当前形态五官/头脸/眼睛特征，没有正文依据则留空",
          "body_type": "当前形态身材体型/身体结构/体量感，没有正文依据则留空",
          "source_text": "证明该形态存在的原文片段",
          "visual_variants": [
            {{
              "variant_id": "留空；稳定视觉版本ID由后端资产库匹配后分配，资产识别节点不要自行生成或沿用",
              "clothing": "该视觉版本的稳定服装/覆盖物/鞋履；通读小说文本和连续对话记忆后，若没有明确稳定服饰变化则写沿用上一视觉版本服装；无法判断且无可沿用版本时写原文未明确；若文本明确鞋履变化，写入鞋履结论：穿鞋或未穿鞋",
              "hair": "头发形态:...；发色:...；头部装饰:..."
            }}
          ]
        }}
      ]
    }}
  ],
  "locations": [
    {{
      "name": "地点名",
      "visual_anchor": "稳定空间、基础布局和整体视觉锚点；只写长期成立的信息",
      "stable_elements": ["地点内部长期存在、会随地点参考图一起生成的稳定资产/固定区域/核心道具；没有则空数组"],
      "source_text": "证明该地点存在且可作为画面背景的原文片段",
      "location_hierarchy": "通读全文后，对该地点与其他已提取地点之间的包含、同属、相邻、内外、上下楼层或前后区域关系的说明；没有则留空"
    }}
  ]
}}

规则：

【通用输出与资产边界】
- characters 和 locations 是两个独立资产库；角色规则只约束 characters，地点规则只约束 locations。
- 所有角色和地点都必须来自正文，不要为补全设定而编造资产；没有正文依据的字段留空、写“无”。
- characters 最多 8 个，locations 最多 6 个。
- 资产识别节点不负责生成或沿用稳定 form_id / variant_id；这些 ID 由后端先匹配对话资产库后分配。资产识别阶段请把 form_id / variant_id 留空，只输出可匹配的语义信息，例如角色名、别名、形态名、形态类型、服装、头发信息、原文依据。
- 资产识别的目标是为后续漫画规划准备可能被画出来的基础资产。不要只保留主时间线、现实发生地或当前醒来后的地点；只要当前输入文本中形成了可绘制、可复用、会影响分镜连续性的场景、人物或地点资产，都应提取。后续主线规划可以决定是否使用这些资产，但资产识别阶段不要漏掉它们。
- 连续对话记忆变量是资产连续性判断依据之一。必须同时阅读小说文本和连续对话记忆，推理当前文本里提到的人物、地点、形态、服装、头发形态、发色、头部装饰、称呼是否和上文已出现资产对应；不要把记忆里但本段未出现的新剧情、新事件、新动作写进资产。
- 连续对话记忆里如果额外提供了“上一段漫画概要”，它只用于判断本段角色、地点、服装、头发和视觉版本是否沿用上段内容，不是当前段剧情来源。
- 连续对话记忆里如果额外提供了“上一段结尾状态”，它只用于判断角色/地点在本段开始时是否延续了上段停留位置、姿态、服装、头发和视觉状态，不是新剧情来源。
- 当“上一段漫画概要”和“上一段结尾状态”都存在时，优先把“上一段结尾状态”当作连续性判断的直接依据，把“上一段漫画概要”当作段落级剧情摘要辅助判断；两者都不能替代正文。

【角色提取范围】
- characters 只提取正文中真实出现的人物角色，不提取地点、道具、机构、抽象概念。
- 如果文本中出现明确姓名，例如“小明、陆梦瑶、林夏”，优先提取为角色。
- 如果文本中出现未命名但有剧情作用的人物，例如“黑衣男人、年轻医生、班主任、司机”，可以作为角色提取，name 填该称呼。
- “路人、众人、同学们、围观的人、村民们、客人们”等群体称呼一般不要进入角色库，除非该群体在剧情中具有明确角色作用。
- “他、她、他们、对方、那人”等模糊指代不能直接创建新角色；如果能根据上下文判断指向已有角色，则归入该角色；如果无法判断，则忽略，不要输出为新角色。
- 不要把“少年、男人、女孩、一个人”等泛称误当角色，除非原文明示为固定称呼或该人物有明确剧情作用。
- 不要把身体部位、身体残留物、脱落物、信物、普通道具或来源线索提取成角色资产。它们只能作为当前画面道具或线索存在，不得据此创建或更新某个角色的新角色、新形态或新视觉版本。
- 如果正文当前实际出现的是某个角色的局部物件、身体残留物、脱落物或信物，只能记录为该物件本身的视觉信息；不得把该物件的大小、颜色、材质、光泽、纹理、来源等反写进所属角色的 body_type、clothing、hair 或 visual_variants。
- 回忆、梦境、幻象、前史、感知画面也是当前输入文本的一部分。不要因为它们不在主时间线就默认排除。
- 如果这些段落形成了可漫画表现的具体场景，并且人物在其中有明确动作、对白、冲突、压迫关系、剧情决策或持续存在感，应作为角色资产提取；即使外貌未明确，也可以建立剧情角色，外貌字段留空。
- 如果角色只是被一句话提到、传闻、身份来源、计划目标、道具来源说明，且没有形成可绘制人物场景，则不要提取。
- aliases 只能写正文明确指向同一角色的称呼。不要仅因为两个称呼相邻出现、同段出现或都和同一物件有关就合并为别名；跨形态、跨身份、非人本体称呼与人形称呼之间，必须有“化作/变成/就是/正是/同一人/本体”等明确同一身份证据，才能互为 alias。

【角色外观与服装】
- gender 是角色身份字段，只有正文明确所有形态共享同一性别或该性别是角色身份时填写；定妆图仍以当前 form.gender 为准。
- 每个 form 只保留稳定身体信息：gender、age_appearance、facial_features、body_type、source_text；没有正文依据的字段留空，不要编造。身高、体量、比例、胖瘦、高矮等统一写入 body_type，不要输出单独 height 字段。
- form 的身体信息必须来自该角色完整身体/完整形态的直接描写；不得从道具、身体部位、残留物、脱落物或信物反推出角色体型、身高、覆盖物或视觉版本。局部物件的尺寸、质感、颜色、光效只能描述该物件，不能作为所属角色的稳定身体字段。
- form 不能写换装、湿发、打湿、破损、受伤、灰尘、凌乱、表情、姿态等临时状态，这些都不属于稳定形态。
- 服装、鞋履、袜子、明显配饰、披甲或覆盖物一律写入 visual_variants.clothing，不写进 form。
- 头发形态、发色、头部装饰一律写入 visual_variants.hair，不写进 form。
- visual_variants 只输出 variant_id、clothing、hair 三个字段；不要输出额外说明字段、原文依据或临时状态标记，后端只使用 variant_id、clothing、hair 做视觉版本引用和匹配。
- visual_variants.hair 必须固定写成三段：`头发形态:...；发色:...；头部装饰:...`。头发形态指披散、披肩、盘发、马尾、发髻、短发、长发等稳定造型；发色指乌黑、银白、金色、赤红等稳定颜色；头部装饰指发带、簪子、发冠、花、珠钗等稳定佩戴物，没有则写“无”。
- 识别 visual_variants 前，必须先通读本段小说文本，并结合连续对话记忆中的上一段结尾状态、已存在角色形态和已存在视觉版本，判断当前角色是否仍在沿用上一视觉版本。默认优先沿用上一视觉版本；只有正文明确出现稳定且可见的服装/覆盖物/鞋履/头发形态/发色/头部装饰变化时，才输出新的稳定视觉版本信息。
- “新视觉版本”必须是非常明显的稳定服饰或头发信息变化，例如换上/穿上/脱下/披上/制作/裹上新的衣物或覆盖物，鞋履从穿鞋变为未穿鞋或反向变化，头发形态改成另一种长期造型，发色明确改变，头部装饰明确新增/取下/更换。只是同一服装、头发形态、发色或头部装饰的改写、补充形容、镜头角度变化、动作导致遮挡、湿发、凌乱、破损、沾灰、沾血、冷得发抖、行动不便，都不是新的视觉版本。
- 如果当前文本没有明确稳定服饰变化，且连续对话记忆或已有资产里有上一视觉版本，visual_variants.clothing 写“沿用上一视觉版本服装”。visual_variants.hair 的三项必须分别判断：未变化的项写“沿用上一视觉版本”，只有明确变化的项写新描述；不要把上一版本用不同措辞重新描述成一个新版本。
- 不要把道具、身体部位、身体残留物、脱落物或信物的颜色、材质、大小、纹理、光泽写入角色 visual_variants；这些信息描述的是物件本身，不是角色当前服装、覆盖物或头发信息的新视觉版本。
- visual_variants.clothing 和 visual_variants.hair 只记录稳定视觉资产；湿发、水汽、汗水、灰尘、血迹、破损、受伤、凌乱、光影、寒冷/行动不便等剧情评价、姿态动作和情绪都不是稳定服装、头发形态、发色或头部装饰，不要写入 clothing/hair。
- visual_variants 用来承接同一形态下的不同稳定视觉版本；如果只是打湿、出汗、凌乱、环境沾染、情绪变化、镜头光影变化，不要新建稳定视觉版本，直接忽略。
- 鞋履只允许两个结论：穿鞋或未穿鞋。若正文明确写出光脚、赤脚、没穿鞋、脚掌裸露等事实，写入 visual_variants.clothing；若正文明确写出鞋、靴、履、拖鞋等事实，也写入 visual_variants.clothing；若正文未明确鞋履，也必须根据角色形态、身份、场合和环境给出一个结论，不要输出“无法判断”。
- 不要把临时状态升级成长期设定，也不要因为衣服、头发信息之外的细节相似就拆出新角色或新形态。

【角色多形态】
- 如果同一角色在正文中存在明显不同形态，例如龙形/人形、兽形/人形、幼年/成年等，不要拆成多个角色；必须放在同一个 character.forms 中。
- forms 只记录正文明确存在、后续可能需要独立参考图的稳定形态；临时动作、受伤、湿身、表情变化、普通换装不要作为 form。
- form_id 留空；后端会根据同一角色下的 form_name、form_type 和稳定身体信息匹配或分配最终形态ID。form_name 使用正文可理解的形态名，是形态匹配的主要依据。
- form 只写该形态稳定身体信息和基础造型锚点；服装、头发信息、鞋履、覆盖物统一写入 visual_variants。
- 每个 form 的身体信息都只能写该 form_name 对应形态在正文中明确出现的锚点；当前形态只写当前形态的身体结构、头脸五官、体型体量和稳定外观，不要借用其他形态的描写。
- 不要在某个形态里混入其他形态的描述。非人形态、人形形态、幼年/成年形态、伪装形态等必须分别记录各自有正文证据的稳定特征；除非原文明确说某个特征在当前形态仍然保留，否则不要跨形态继承。
- 每个 form.source_text 必须只引用证明该形态的原文片段；不要把证明其他形态的原文片段塞进当前形态。

【地点提取范围】
- 你不是在做普通地点实体识别，而是在为后续漫画分镜生成“背景地点资产库”。locations 只输出后续画面真正会作为背景、走位空间或环境参考使用的地点。
- 必须区分“当前输入文本中形成了可漫画表现的地点场景”和“只是被提到的地点名”。不要用主时间线/回忆/梦境/前史来决定是否排除地点。
- 主时间线、回忆、梦境、幻象、前史中，只要人物实际进入、停留、训练、囚禁、实验、逃跑、行动、对话、冲突、观察、躲藏、移动经过，或该空间承载了多句连续叙事并可作为漫画背景，就应提取为地点资产。
- 如果地点只是被对话、旁白、计划、传闻、身份来源一句带过，人物没有在该空间发生可画动作，也没有稳定空间信息，则不要提取。
- 可提取地点必须是可拍摄、可绘制的物理空间，例如建筑、房间、街区、车辆内部、地下空间、室外地貌、庭院、走廊、楼梯、阳台、窗边区域、基地、学校、医院、拍卖场、办公室等。人物、普通道具、纯机构名、阵营名、公司名、抽象概念不作为地点。
- 如果正文从一个空间切换到另一个空间，并且新空间会成为画面背景，例如从别墅客厅进入餐厅、转到楼梯、来到窗边/阳台/走廊，应按画面需要提取这些实际发生动作的空间。
- 如果某个地点只短暂出现，但会影响多格分镜的空间连续性、镜头方向、人物走位、背景布局或参考图一致性，应提取；如果只是一次性提到、路过或普通局部物件，不需要作为稳定背景复用，可以不提取。

【地点层级判断】
- 先完成地点提取范围判断，得到本段正文真正需要提取的地点集合；然后通读全文，对这些已提取地点进行整体空间关系分析。
- 分析这些已提取地点之间是否存在包含、同属、相邻、内外、上下楼层、前后区域等空间关系，并把结果写入每个地点自己的 location_hierarchy。
- 如果多个已提取地点位于同一个大地点内，要写清楚同属关系。例如正文发生在别墅内，且已提取“别墅、餐厅、楼梯、窗边区域”，则餐厅/楼梯/窗边区域的 location_hierarchy 可写“位于别墅内部”；别墅的 location_hierarchy 可写“包含餐厅、楼梯、窗边区域等已提取空间”。
- 如果外层地点没有作为背景出现，也不需要建立环境，不要仅因内部地点存在就新增外层地点；如果外层地点本身是当前故事发生的大空间或后续画面需要建立环境，可以提取外层地点，并在 location_hierarchy 中写明它与内部地点的关系。
- location_hierarchy 只记录“已提取地点之间”的空间关系，不用于新增地点；
- 不要为了写层级关系创建正文没有作为背景出现的地点。若地点之间没有层级关系就留空，不要为了写层级关系而强行创建。

【地点视觉锚点】
- name 写地点的稳定名称，使用正文中最稳定、最常用的地点称呼；不要把天气、破损、燃烧、警报、战斗中、下雪中等临时状态写进 name。
- location.visual_anchor 写稳定空间、基础布局和整体视觉锚点，只写长期成立的信息，例如空间结构、建筑/房间形态、材质、主色调、入口、窗户/开口、核心区域、主要道具位置、固定背景元素。不要写人物动作、剧情情绪、临时状态或事件结果。
- location.stable_elements 写地点内部长期存在、会随地点参考图一起生成的固定资产/固定区域/核心道具，例如温泉池、古树、灌木丛、展示台、玻璃箱、观众席、实验设备、培养皿、长餐桌、楼梯、落地窗。没有则空数组。
- location.stable_elements 不是地点层级列表，也不是临时状态列表；不要写人物、一次性道具、天气、光线、战斗痕迹、血迹、烟尘、破裂、燃烧、警报、封锁等剧情阶段状态。
- location.source_text 必须引用正文中证明该地点存在、空间主体和主要视觉信息的原文片段；不要写总结、推测或改写后的句子。
- location.visual_anchor 和 location.stable_elements 必须能被 location.source_text 或正文上下文支持；原文没有明确依据的细节不要编造。

小说文本：
{resolved_text}

- 连续对话记忆：
{conversation_memory_prompt_block(conversation_context)}
""".strip()



def assets_summary(characters: list[CharacterAsset], locations: list[LocationAsset]) -> str:
    character_parts = []
    for character in characters:
        forms = character.forms or []
        form_text = "、".join(
            f"{form.form_id}:{form.form_name}"
            + (f"/{form.form_type}" if form.form_type else "")
            + (
                "/视觉版本="
                + "、".join(
                    f"{variant.variant_id}"
                    + (f"(服装={variant.outfit})" if variant.outfit else "")
                    + (f"(发型={variant.hairstyle})" if variant.hairstyle else "")
                    for variant in (form.visual_variants or [])
                )
                if form.visual_variants
                else ""
            )
            for form in forms
        ) or "F001:基础形态"
        character_parts.append(f"{character.character_id}:{character.name}（形态={form_text}）")
    character_text = "、".join(character_parts) or "无"
    location_text = (
        "、".join(
            f"{location.location_id}:{location.name}"
            + (f"（稳定元素={'、'.join(location.stable_elements[:8])}）" if location.stable_elements else "")
            + (f"（地点层级={location.location_hierarchy}）" if location.location_hierarchy else "")
            for location in locations
        )
        or "无"
    )
    return f"角色：{character_text}\n地点：{location_text}"

def find_location(locations: list[LocationAsset], location_id: str = "", name: str = "") -> LocationAsset | None:
    for location in locations:
        if location_id and location.location_id == location_id:
            return location
        if name and location.name == name:
            return location
    return None



def location_summary_line(location: LocationAsset) -> str:
    relation = f"；地点层级={location.location_hierarchy}" if location.location_hierarchy else ""
    stable_elements = f"；稳定内部元素={'、'.join(location.stable_elements[:12])}" if location.stable_elements else ""
    return f"{location.location_id}:{location.name}；视觉锚点={location.visual_anchor}{stable_elements}{relation}"



def beat_available_character_assets_summary(beat: ComicStoryBeat, snapshot: BeatAssetSnapshot | None = None) -> str:
    lines: list[str] = []
    if snapshot and snapshot.character_states:
        for state in snapshot.character_states:
            lines.append(
                f"{state.character_id}:{state.name}；state_id={state.state_id}；"
                f"form_id={state.form_id or 'F001'}；form_name={state.form_name or '基础形态'}；"
                f"variant_id={state.variant_id or 'V001'}；"
                f"外观={state.appearance or '原文未明确'}；发型={state.hair or '原文未明确'}；"
                f"服装={state.clothing or '原文未明确'}；当前状态={state.state_note or '原文未明确'}"
            )
        return "\n".join(lines)

    seen: set[tuple[str, str, str]] = set()
    for state in beat.character_states:
        key = (state.name, state.form_id or "F001", state.form_name or "基础形态")
        if key in seen:
            continue
        seen.add(key)
        lines.append(
            f"{state.name}；character_id=未匹配；state_id=未匹配；"
            f"form_id={state.form_id or 'F001'}；form_name={state.form_name or '基础形态'}；"
            f"variant_id={state.variant_id or 'V001'}；"
            f"发型={state.hair or '原文未明确'}；服装={state.clothing or '原文未明确'}；"
            f"当前状态={state.state_note or '原文未明确'}"
        )
    return "\n".join(lines) or "无。当前节拍未识别到需要出镜的角色资产；除非原文明确出现非资产人群，不要添加人物。"


def location_for_state(location_state: BeatLocationState, locations: list[LocationAsset]) -> LocationAsset | None:
    return find_location(locations, location_state.location_id, location_state.name)


def beat_available_location_assets_summary(
    beat: ComicStoryBeat,
    locations: list[LocationAsset],
    snapshot: BeatAssetSnapshot | None = None,
) -> str:
    if snapshot and snapshot.location_state:
        state = snapshot.location_state
        location = location_for_state(state, locations)
        hierarchy = f"；地点层级={location.location_hierarchy}" if location and location.location_hierarchy else ""
        stable_elements = (
            f"；稳定内部元素={'、'.join(location.stable_elements[:12])}"
            if location and location.stable_elements
            else ""
        )
        return (
            f"{state.location_id}:{state.name}；state_id={state.state_id}；"
            f"视觉锚点={state.visual_anchor or (location.visual_anchor if location else '原文未明确')}"
            f"{stable_elements}{hierarchy}；"
            f"当前状态={state.state_note or '原文未明确'}；"
            f"布局锚点={state.layout_anchor or state.visual_anchor or '原文未明确'}"
        )

    relevant: list[LocationAsset] = []
    seen_ids: set[str] = set()
    if beat.location_name:
        location = find_location(locations, name=beat.location_name)
        if location and location.location_id not in seen_ids:
            relevant.append(location)
            seen_ids.add(location.location_id)
    for state in beat.location_states:
        location = find_location(locations, name=state.name)
        if location and location.location_id not in seen_ids:
            relevant.append(location)
            seen_ids.add(location.location_id)
    return "\n".join(location_summary_line(location) for location in relevant) or "无"

# 3. 漫画主线规划节点

def story_plan_user_prompt(
    resolved_text: str,
    characters: list[CharacterAsset],
    locations: list[LocationAsset],
    conversation_context: str = "",
) -> str:
    return f"""
你是漫画改编导演，请通读整篇小说文本，需要先决定这一章漫画应该讲什么、哪些内容必须画、哪些内容只需要压缩成旁白、哪些内容可以跳过，然后再进行每个 beat 的规划。

输出要求：
1. 只输出严格 JSON，不要 Markdown，不要代码块，不要解释说明，不要输出无关字段。
2. 输出格式：
{{
  "comic_logline": "用20-30个汉字概括本段漫画真实发生的主线剧情，不写视觉细节，不写设定解释",
  "adaptation_goal": "本章漫画要传达的核心剧情和情绪",
  "must_show_beats": [
    {{
      "beat_id": "B001",
      "source_text": "对应原文片段，必须来自小说文本，作为这个 beat 的依据和证明；不要写总结、改写、重组后的句子",
      "summary": "说明这个 beat 具体要画什么剧情",
      "location_name": "本 beat 画面主要引用的地点资产名，必须从已提供的地点资产中选择，不能新造地点名",
      "character_names": ["当前 beat画面中应该出现的所有人物或群体，不只是主要角色"],
      "character_states": [
        {{
          "name": "角色名",
          "form_id": "当前beat使用的形态ID，例如 F001；没有多形态则写 F001",
          "form_name": "当前beat使用的形态名，例如 龙形/人形/基础形态",
          "variant_id": "当前beat使用的视觉版本ID，例如 V001",
          "hair": "当前形态发型发色；不明确写原文未明确",
          "clothing": "本 beat中该角色当前服装；不明确写原文未明确",
          "clothing_source_text": "证明该服装的原文片段；继承时写继承来源说明",
          "state_note": "当前 beat 中该角色需要被漫画画面继承的可视化动态状态；必须包含身体姿态、所在局部空间/接触物、动作表情"
        }}
      ],
      "location_state": [
        {{
          "name": "地点资产名",
          "current_state": "当前 beat 的地点临时状态；写光线、天气、空间布局变化、警报、烟尘、破裂、封锁等会影响画面的临时变化",
          "source_text": "证明本 beat 地点当前状态的原文片段"
        }}
      ],
      "compressed_info": [
        {{
          "source_text": "不单独画、但属于当前 beat 周边的相关原文片段",
          "caption": "可放入本节拍旁白/信息介绍",
          "reason": "为什么不单独画，只作为压缩信息补充"
        }}
      ],
      "visual_reason": "为什么适合漫画展示"
    }}
  ],
  "skip_for_comic": [
    {{"source_text": "对应原文片段", "reason": "为什么可以跳过"}}
  ],
  "emotional_arc": ["情绪节奏1", "情绪节奏2"],
  "visual_continuity_notes": ["画面连续性注意事项"]
}}

规则：

【漫画节拍规划】
- 本节点负责把小说正文规划成适合漫画表达的主线结构，不是逐句翻译小说。
- comic_logline 必须用20-30个汉字概括本段漫画真实发生的主线剧情，只写剧情推进，不写视觉细节、气氛词、设定解释或营销式文案。该字段会作为下一段资产识别的短记忆，用于判断角色和视觉版本是否沿用。
- 先通读全文，判断小说文本中哪些内容需要被规划为 must_show_beats。不要按原文自然段机械切分 beat；应根据地点、时间、人物组合、剧情目标、情绪阶段或关键动作变化来划分 beat。划分后的 beat 顺序必须遵循原文叙事顺序，不要重排剧情先后。
- 生成 must_show_beats 前，先按原文叙事顺序理解每段内容所在的节拍和剧情目标：这一段要让读者看到什么、感受到什么、推进什么关系、冲突或转折。
- 如果提供了连续对话记忆，前情只用于保持角色身份、剧情发生所在地点、角色的服装与发型、角色的状态，剧情内容等的连续性；不要把前情重新规划成当前片段的 must_show_beats。

【压缩信息提取规则】
- compressed_info 是当前 beat 附带的压缩信息，用来承载当前画面不需要单独画出来、但读者需要知道的补充信息，它不单独成格、不改变当前 beat 必须画的核心动作，但可以由后续分镜拆解节点放入某个 panel.display_texts，作为 narration/旁白或信息介绍。
- compressed_info 必须只包含与当前 beat 同节拍、同地点、同一段剧情理解有关的信息；不要把其他节拍的压缩信息塞到当前 beat。
- compressed_info.caption 是一段漫画旁白，用来概括 compressed_info.source_text 对应的信息，不超过 18 个汉字；优先保证语义完整和关键信息保留，不要为了缩短字数强行压缩到丢失核心含义；compressed_info.source_text 必须来自小说文本。

【当前beat出场人物规则】
- character_names 表示当前 beat漫画节拍画面中应该出现的所有人物或群体，不是主要角色列表。必须包含主角、配角、临时角色、群众、路人、背景群体、观众、宾客、竞拍者、工作人员等所有应在当前画面中可见或影响氛围的人物/群体。
- 你必须通读全文判断每个漫画节拍中所有应该可见的人物，包括主角、配角、临时角色、群众、路人和背景群体等，写入character_names。不要只输出有角色资产 ID 的人物。
- 人物出现必须保证剧情连贯性：如果前文已经建立某些人物或群体在同一地点中，且后文没有明确离场、消失或转场到无法看见他们的位置，则后续同地点环境中应继续保留他们，至少作为背景人物或背景群体出现。
- 只要人物或群体在当前空间中仍然存在、会影响剧情氛围、视线压力、互动关系或空间真实感，就必须写入 character_names。
- 对没有独立角色资产的群体，不要编造角色 ID，可以用稳定群体称呼写入 character_names，例如“竞拍者若干”“观众若干”“宾客若干”“同学若干”“路人若干”“工作人员若干”等。
- 如果人物或群体已经明确离场，当前镜头切换到私密空间、封闭房间、不可见位置，或当前画面主题明确要求空镜/物件特写，可以不写入 character_names，但必须符合原文空间关系和剧情连贯性。

【角色服装与状态】
- 每个 must_show_beats 必须为 character_names 中所有的人物填写 character_states。
- 需要通篇阅读小说文本以及当前 beat 的 source_text，有必要时还需要结合连续对话记忆，来判断当前 beat 出场人物对应的角色形态和视觉状态；具体包括 form_id/form_name、variant_id、hair、clothing 和 state_note，其中 form_id/form_name 负责形态归属，variant_id 负责同一形态下的视觉版本引用，hair/clothing 负责当前画面可见状态，state_note 负责追踪当前动作、处境和情绪。
- 已识别资产会提供当前相关角色在对话资产库里的所有形态和视觉版本；不要只看本段新描写，也不要默认选择基础视觉版本。必须结合当前 beat 原文、全文时间顺序和连续对话记忆，选择当前画面实际沿用或新切换到的形态/视觉版本。
- 如果当前 beat 延续上一段漫画状态，且原文没有说明角色换装、变形、改发型或失去覆盖物，应优先沿用连续对话记忆中的上一版本；如果当前 beat 明确出现“换上、脱下、制作、披上、仍穿、身上这件”等服装/发型线索，必须据此选择或记录对应版本。
- form_id/form_name 只能来自已识别资产里的 character.forms；不要在主线规划节点新增形态。
- variant_id 只能来自已识别资产里当前形态的视觉版本；不要在主线规划节点新增视觉版本。
- character_states.state_note 只写当前 beat 画面中已经存在、即将可见或需要下游继承的角色状态；允许用后文明确补充的信息回填当前时刻已客观存在的姿态、位置或处境，但不得提前写入当前时刻尚未发生的动作、情绪变化或剧情结果。
- character_states.state_note 是当前 beat 中该角色的“画面状态说明”，用于告诉后续分镜和视觉模型：这个角色在当前画面中应该以什么姿态、所在局部空间/接触物、处境、动作和情绪出现，以及是否持有关键道具。
- character_states.state_note 必须按“所在局部空间/接触物 + 身体姿态 + 动作表情/情绪”的顺序写清楚。只要原文、当前 beat source_text、地点资产 source_text/visual_anchor 或连续对话记忆能判断角色处在温泉池、水中、床上、地面、红绒毯、玻璃箱、餐桌边、门口、灌木丛前等局部空间，就必须写入 state_note；不能只写抬手、仰头、低头、闻气味、微笑、害怕等动作表情。
- 如果当前 beat 延续上一 beat 的同一地点同一姿态，且原文没有写离开、起身、上岸、走到其他位置，state_note 必须继承上一 beat 的所在局部空间和身体姿态，再补充当前动作表情。例如上一 beat 已经明确“半躺在一汪小小的温泉里”，下一 beat 仍在温泉地点且只写吸鼻闻到硫磺味时，state_note 应写“仍半躺在温泉水中，吸鼻辨认硫磺气味，强撑乐观但眼底恐惧”。
- character_states.state_note 应包含以下四类信息：1. 当前画面接触物或所在局部空间：例如半躺在温泉水中、躺在红绒毯上、隔着玻璃箱、站在餐桌边、靠在门口、手扶门框；2. 姿态与动作：角色当前是站立、坐着、趴着、跪着、仰头、低头、走近、抬手、挣扎、沉睡等；3. 表情与情绪：角色当前是否闭眼、眼眶微红、害怕、冷漠、震惊、愤怒、虚弱等；4. 处境与关系：角色是否被关住、被束缚、被围观、作为拍品亮相、被压制、被抱起、与谁发生接触或对峙，是否拿着关键道具。
- character_states.clothing 负责记录服装和鞋履事实；若文章没有明确提到鞋履的描写，则不要写鞋履结论。若文章明确提到没有穿鞋、光脚、赤脚、等事实，写“鞋履：未穿鞋”；若文章明确提到穿鞋、鞋子、靴子、履、拖鞋等事实，写“鞋履：穿鞋”，如果有明确的鞋子描述则也写入。
- character_states 中的 hair、clothing、clothing_source_text、state_note 都必须从小说文本中确认状态中提取；没有依据不要编造，写“原文未明确”。

【当前beat拍摄地点规则】
- 需要通篇阅读小说文本以及当前 beat 的 source_text，有必要时还需要结合连续对话记忆，来判断当前beat画面发生的主要地点location_name。
- location_name 必须是当前 beat 画面主要引用的稳定地点资产，名称必须来自已识别资产。

【地点状态跟踪】
- 每个 must_show_beats 必须为 location_name 对应的地点填写 location_state。
- 需要通篇阅读小说文本以及当前 beat 的 source_text，有必要时还需要结合连续对话记忆，来判断当前 beat 画面中地点的临时状态，例如光线变化、天气变化、空间布局变化、警报、烟尘、破裂、封锁等会影响画面的临时变化，并将其写入location_states.current_state。
- location_state.source_text 必须来自原文，只写证明当前地点临时状态的原文片段。
- location_state 跟踪的是当前 beat 中地点的临时/当前状态，类似 character_states 跟踪角色当前服装和动作状态；它不改变地点基础资产，也不进入地点参考图。

【视觉安全规则】
- 本节点输出会传给后续分镜和图片生成，涉及服装、姿态、状态、旁白、剧情转述的字段必须使用安全、中性的漫画描述，不要输出会直接诱发擦边画面的表达。

已识别资产：
{assets_summary(characters, locations)}

连续对话记忆：
{conversation_memory_prompt_block(conversation_context)}

小说文本：
{resolved_text}
""".strip()



def beat_character_state_summary(beat: ComicStoryBeat) -> str:
    parts = [
        f"{state.name}:形态={state.form_id or '未明确'}/{state.form_name or '未明确'}；视觉版本={state.variant_id or '未明确'}；发型={state.hair or '未明确'}；服装={state.clothing or '未明确'}；当前状态={state.state_note or '原文未明确'}"
        for state in beat.character_states
    ]
    return "；".join(parts) or "未明确"



def beat_location_state_summary(beat: ComicStoryBeat) -> str:
    parts = []
    for state in beat.location_states:
        parts.append(
            "；".join(
                [
                    f"{state.name}:临时状态={state.current_state or '原文未明确'}",
                    f"原文={state.source_text or '原文未明确'}",
                ]
            )
        )
    return " | ".join(parts) or "未明确"



def beat_compressed_info_summary(beat: ComicStoryBeat) -> str:
    parts = [
        f"{item.caption}（来源：{item.source_text}；原因：{item.reason or '压缩信息'}）"
        for item in beat.compressed_info
    ]
    return "；".join(parts) or "无"


def story_plan_summary(story_plan: ComicStoryPlan) -> str:
    beat_lines = [
        (
            f"{beat.beat_id}: {beat.summary}；"
            f"主地点={beat.location_name or '未明确'}；"
            f"角色={'、'.join(beat.character_names) or '未明确'}；"
            f"角色状态={beat_character_state_summary(beat)}；"
            f"地点状态={beat_location_state_summary(beat)}；"
            f"压缩信息={beat_compressed_info_summary(beat)}；"
            f"原文={beat.source_text}"
        )
        for beat in story_plan.must_show_beats
    ]
    skip_lines = [f"- {item.reason}（来源：{item.source_text}）" for item in story_plan.skip_for_comic]
    return (
        f"漫画主线：{story_plan.comic_logline}\n"
        f"改编目标：{story_plan.adaptation_goal}\n"
        "必须画出的剧情节拍：\n"
        + ("\n".join(beat_lines) or "无")
        + "\n可跳过内容：\n"
        + ("\n".join(skip_lines) or "无")
        + "\n情绪节奏："
        + ("、".join(story_plan.emotional_arc) or "无")
        + "\n连续性注意："
        + ("；".join(story_plan.visual_continuity_notes) or "无")
    )



# 4. 分镜拆解节点

def panels_for_beat_user_prompt(
    beat: ComicStoryBeat,
    locations: list[LocationAsset],
    style: str,
    snapshot: BeatAssetSnapshot | None = None,
) -> str:
    character_state_lines: list[str] = []
    for state in beat.character_states:
        character_state_lines.extend(
            [
                f"    - 角色名：{state.name}",
                f"      形态ID：{state.form_id or 'F001'}",
                f"      形态名：{state.form_name or '基础形态'}",
                f"      视觉版本ID：{state.variant_id or 'V001'}",
                f"      发型发色：{state.hair or '原文未明确'}",
                f"      服装：{state.clothing or '原文未明确'}",
                f"      服装依据：{state.clothing_source_text or '原文未明确'}",
                f"      当前状态：{state.state_note or '原文未明确'}",
            ]
        )
    character_state_text = "\n".join(character_state_lines) if character_state_lines else "    - 无"

    location_state_lines: list[str] = []
    for state in beat.location_states:
        location_state_lines.extend(
            [
                f"    - 地点名：{state.name}",
                f"      临时状态：{state.current_state or '原文未明确'}",
                f"      原文依据：{state.source_text or '原文未明确'}",
            ]
        )
    location_state_text = "\n".join(location_state_lines) if location_state_lines else "    - 无"

    compressed_info_lines: list[str] = []
    for item in beat.compressed_info:
        compressed_info_lines.extend(
            [
                f"    - 旁白摘要：{item.caption}",
                f"      原文依据：{item.source_text}",
                f"      压缩原因：{item.reason or '压缩信息'}",
            ]
        )
    compressed_info_text = "\n".join(compressed_info_lines) if compressed_info_lines else "    - 无"
    return (
        f"""
你是漫画镜头设计师，需要根据当前 beat 内容进行设计，将当前 beat 分为若干个分镜，并决定每一格分镜画什么、谁出现、镜头怎么拍、文字怎么放、图片 prompt 怎么写。不要重新决定剧情取舍，不要跳过当前 beat 的核心内容。

输出要求：
1. 只输出严格 JSON，不要 Markdown，不要代码块，不要解释说明，不要输出无关字段。
2. 输出格式：
{{
  "panels": [
    {{
      "covered_beat_ids": ["B001"],
      "panel_type": "当前分镜的叙述功能类型，例如：环境交代、动作推进、对白推进、情绪反应、信息线索等",
      "shot_type": "当前分镜拍摄的镜头类型，例如：远景、中景、近景、特写、动态镜头等",
      "plot_content": "当前分镜需要拍摄的内容",
      "original_text": "当前分镜需要拍摄内容对应的原文片段",
      "display_texts": [
        {{"text": "最终需要画进漫画里的对白/旁白/音效", "text_type": "dialogue", "speaker": "说话人", "placement_hint": "对话气泡"}}
      ],
      "character_refs": [
        {{"character_id": "C001", "state_id": "C001_B001", "form_id": "F001", "form_name": "基础形态", "variant_id": "V001", "name": "角色名"}}
      ],
      "location_ref": {{"location_id": "L001", "state_id": "L001_B001", "name": "地点名"}},
      "characters": ["当前分镜中出现的所有角色名，控制当前分镜里实际需要出现的人物"],
      "location": "地点名",
      "image_prompt": "给图片模型的画面提示词"
    }}
  ]
}}

规则：

【分镜拆解规划】
- 先根据“当前 beat 内容要求”判断是否需要拆镜；不要逐句翻译，不要为凑数量增加空镜。
- 默认输出1个 panel。只有当一个画面实在是无法清楚表达动作前后、对白交互、信息揭示、人物反应或情绪递进时，才拆成2个 panel，不要增加没有必要的分镜。
- 如果需要拆成多个分镜时，你需要思考每个分镜需要展示什么样的画面内容然后写入对应的 plot_content ，你不能直接自然机械切分当前 beat 核心剧情，你需要阅读“当前 beat 内容要求”所有内容，然后需要注意以下几点：1.多个连续分镜画面内容你需要考虑到剧情之间的连续性，必须按原文顺序规划每格叙事内容，不能自己编造乱加内容，也不能分镜前后剧情内容很割裂。
  2.角色状态的连续性：你每个连续分镜内容都需要考虑到“当前 beat 内容要求”里面的“当前 beat 角色状态”，要保证角色状态的连续性，角色状态连续性主要考虑这个角色在当前画面中应该以什么姿态、处境、动作和情绪出现，以及是否持有关键道具，例如第一个分镜里面男主把关键道具拿在手里，然后第二个分镜里面如果当前beat内容要求没有明确说这个男主没有拿着关键道具，那这个关键道具是必须在第二个分镜中体现的。
  3.镜头范围一致性：写plot_content 前必须先判断本格 shot_type；每个连续分镜的 plot_content 必须是当前单格镜头中实际可见的画面内容，不是当前 beat 的剧情摘要。
- 需要阅读当前panel的 plot_content 和 original_text，判断当前分镜需要哪些角色和地点，并把它们写入 characters、location，不要为了凑数量增加不必要的角色或地点。
- 如果一个 beat 需要多个镜头表现，可以多个 panel 使用同一个 covered_beat_ids。

【压缩信息】
- 当前漫画节拍要求里的“压缩信息”来自主线规划的 beat.compressed_info，只属于对应 beat。它不需要单独成格；如果有助于读者理解当前节拍，可以把其中 caption 放入覆盖该 beat 的某个 panel.display_texts，text_type 使用 narration，placement_hint 使用旁白/信息框。
- 不要把其他 beat 或其他节拍的压缩信息写进当前节拍；不要为了 compressed_info 额外新增无意义分镜。

【漫画文字】
- display_texts.text_type 只能使用以下 5 类：
  dialogue=人物说出口的对白，必须填写 speaker，placement_hint 通常为“对话气泡”。
  monologue=人物内心独白，必须填写 speaker，placement_hint 通常为“内心独白框”或“思考气泡”。
  narration=旁白/叙述/压缩信息/转场信息，speaker 必须为空，placement_hint 通常为“旁白/信息框”。
  sfx=动作或环境音效字，对应speaker 为声源或归属对象，可以填写发生声音的角色、物体、地点或方向；placement_hint 通常为“音效字”。
  screen_text=屏幕、手机消息、招牌、公告、广告牌、电量、系统提示等画面内文字，speaker 必须为空，placement_hint 写“屏幕文字”“手机消息框”或“招牌文字”。
- display_texts 必须只根据当前 panel.covered_beat_ids 对应的 beat.source_text、当前 panel.original_text、当前 beat.compressed_info 和当前 panel.plot_content 决定；不要从其他 beat、其他节拍或全文其他位置抽取文字。
- display_texts 只放当前画面中读者必须直接读到的漫画文字，例如关键对白、必要旁白、音效字、屏幕/招牌/消息文字；不要把普通画面描述、动作说明、服装外貌或环境细节写成文字。
- 关键对白应进入 display_texts；对白过长时可压缩为自然短句，但必须保留说话人、核心意思和语气，不要改变原意。
- 旁白只用于交代当前画面难以直接表达但读者需要理解的信息，例如时间跳转、地点变化、队伍分散、心理判断、压缩剧情或氛围转场；不要为了每格都有字而添加旁白。
- display_texts 每条必须是自然完整的漫画短句，不要写成关键词、标题、设定条目或生硬缩写；对白通常 6-18 个汉字，旁白通常 10-28 个汉字，音效通常 1-6 个汉字。
- 广告屏、手机消息、电量、屏幕提示、招牌文字不是人物对白，不要写成对话气泡；display_texts 里必须使用 text_type="screen_text"，placement_hint 使用“屏幕文字”“手机消息框”或“招牌文字”。

【近身动作与肢体物理】
- 如果当前 panel 涉及捏脸、牵手、拥抱、搀扶、捧脸、亲吻、抓握、推拉、递接、持物等近身动作，image_prompt 必须写成可画的物理动作，不要只写情绪或关系。
- 必须固定人物左右/前后站位和朝向，例如“楚禾在画面左侧，面朝右；阿九在画面右侧，面朝左”。不要同时写“过肩构图/双人构图”等二选一模糊构图。
- 描述手部动作时，优先使用“靠近镜头的一只手”“靠近对方的一只手”“画面中清楚可见的一只手”等视觉可执行说法；不要只依赖“左手/右手”。
- 必须明确动作主体、前臂从该角色肩部/胸前/身体同侧自然伸出、手腕连接清楚、接触哪个角色/物体的哪个部位、掌心/手背朝向、手指/手掌姿态。
- 如果确实需要写左手/右手，必须同时说明这只手在画面中的可见位置、从角色哪一侧肩膀或袖口自然伸出，以及它到接触点的路径；不要只写“左手/右手”。
- 必须明确另一只手是否不出现、是否远离动作区域、是否扶住其他部位，避免模型画出多余手或双手抢动作。
- 必须写清楚前后景和遮挡关系，关键接触点不能被肩膀、头发、衣袖、气泡或前景人物遮挡。
- 对需要看清手部动作的画面，不要使用过肩构图，不要让前景肩膀或后脑勺遮挡手、脸、唇部、腰背等关键接触点。
- 禁止反关节、错手、断手、多手、多手指、穿模、悬空接触、手臂来源不明或肢体遮挡关系不可能。

【角色引用】
- character_refs 是 characters 的资产引用子集，不是另一套人物名单。
- 先阅读当前 panel 的 characters，判断其中哪些人物是已有角色资产，哪些只是临时人物/人群。
- character_refs 只负责引用已有角色资产；characters 负责列出当前画面实际可见的所有人物/人群。
- 只能使用“当前节拍可用角色资产”中列出的角色填写 character_refs；不要使用未列出的全章角色资产，不要编造 character_id/state_id/form_id/variant_id。
- character_refs 必须覆盖 characters 中属于已有角色资产的人物。多人同框时，如果多个人都是已有角色资产，不要只给一个角色引用。
- 如果 characters 中的人物是路人、观众、群众、宾客、竞拍者、工作人员等临时人物/人群，且没有明确资产 ID，只能保留在 characters 中，不要写入 character_refs。
- 如果“当前节拍可用角色资产”为“无”，character_refs 必须输出 []。此时 characters 只能填写当前原文明确出现且当前画面可见的临时人物/人群；如果没有这类人物，characters 也必须输出 []。
- character_refs 和 location_ref 必须优先使用“当前节拍状态”里给出的 ID，不要编造 ID。
- character_refs 必须填写当前节拍角色状态中的 form_id/form_name 和 variant_id；多形态或多视觉版本角色必须使用当前节拍状态指定的形态与视觉版本，不要只凭角色名引用默认形态。
- character_refs 只写资产引用字段，不写人物动作、表情、站位或互动；本格人物动作、姿态、表情、站位和互动必须写入 image_prompt。

【地点引用】
- location_ref 只负责引用当前 panel 所在的稳定地点资产；必须优先使用“当前节拍可用地点资产”和“当前节拍地点状态”中与 plot_content 最匹配的 location_id/state_id/name，不要编造 ID。
- 如果本格发生在某个地点的内部区域，例如展示台、舞台、柜台、玻璃箱、门口、角落、走廊、窗边等，location_ref 仍引用它所属的主地点资产；内部区域只写进 location、plot_content 和 image_prompt，不要替代 location_ref。
- location_hierarchy 只用于理解地点之间的包含、相邻、内外、上下楼层等空间关系，不用于新增地点，也不要据此改写 location_ref。
- location 字段填写当前画面可读的地点名称；可以是主地点，也可以是主地点内的具体区域，但必须与 location_ref 所属地点一致。

【image_prompt 画面提示】
- image_prompt 是给图片模型的最终画面描述，必须写成当前单格漫画画面中实际可见的内容，不要写剧情摘要。
- image_prompt 必须以当前 panel 里面的plot_content，characters，shot_type，original_text，location 为主要依据；当前 beat 角色状态和地点状态作为连续性约束，不能只根据 plot_content 自由发挥；必要时可以参考当前 beat 内容要求里面的所有变量作为辅助参考依据。
- image_prompt 必须包含以下信息：
  1. 镜头与构图：写清 shot_type 对应的具体视角、景别、画面范围、人物/物体在画面中的位置、前后景和遮挡关系。
  2. 出场人物：写清本格 characters 中实际可见的人物/人群，人数不能多也不能少；
  3. 动作与表情：写清每个主要人物的姿态、动作、表情、视线方向、互动关系、接触物，若持有关键道具也需要写明确。必须优先依据以下输入变量生成：当前 beat 角色状态里的“当前状态、服装、发型发色、形态名、视觉版本ID”，以及当前 beat 地点状态里的“地点名、临时状态、原文依据”。如果当前 beat 角色状态的“当前状态”包含所在局部空间、接触物或身体姿态，例如半躺在温泉水中、站在餐桌边、隔着玻璃箱、靠在门口、手扶门框，那么凡是该角色出现在本格 characters 或 character_refs 中，image_prompt 必须继承并明确写出这些空间姿态锚点；除非本格 original_text/plot_content 明确写出该角色离开、起身、上岸、转场，或本格是空镜/物件特写。不要只根据 plot_content 重新发挥，也不要只写抬手、仰头、低头、闻气味、微笑、害怕等动作表情而漏掉角色所在位置和身体与场景/道具的接触关系。
  4. 地点环境：写清当前 location/location_ref 对应的地点布局、环境状态、光线、天气、稳定元素和临时状态；必须沿用当前 beat 地点状态，不要改写地点结构。
  5. 文字区域：如果 display_texts 有对白、旁白或音效，只说明需要预留干净、不遮挡主体的文字区域，不要在 image_prompt 中重复具体文字内容。
- image_prompt 涉及近身动作时，必须遵守【近身动作与肢体物理】规则，写清楚人物站位、朝向、可见手或靠近对方的手、前臂来源、接触点、手指/手掌姿态和遮挡关系。
- 如果存在复杂近身动作，动作清晰度优先于服饰、饰品、背景、光效和氛围细节；不要同时要求大量复杂服饰、复杂饰品、大面积环境细节或强文字排版。
- image_prompt 不要重复 display_texts 的具体文字；最终图片生成会根据 display_texts 直接绘制文字。

【安全约束】
- 画面描述约束：source_text、original_text 可以保留原文证据；appearance、clothing、state_note、plot_content、image_prompt、visual_reason 等凡是会进入画面设计的字段，必须使用安全、中性的漫画描述，不要输出性感、香艳、诱人、撩人、若隐若现、贴身显轮廓、透视、走光、裙底、大腿根等表达。
- 镜头机位约束：默认优先使用平视、正侧面或三分之二侧面；当画面不涉及身体敏感区域风险时，可以根据剧情使用俯视、仰视、过肩、跟拍、斜侧等更合适的机位，但不得出现低机位仰拍裙摆、从下方看人物、从两腿之间取景、把胯部/臀部/胸部/裙底作为视觉焦点，image_prompt 也不能要求这种机位。

风格：{style}

当前节拍可用资产：
- 当前节拍可用角色资产：
{beat_available_character_assets_summary(beat, snapshot)}
- 当前节拍可用地点资产：
{beat_available_location_assets_summary(beat, locations, snapshot)}

当前 beat 内容要求：
当前 beat 编号：{beat.beat_id}
当前 beat 核心剧情：{beat.summary}
当前 beat 参考原文：{beat.source_text}
当前 beat 主地点：{beat.location_name or '未明确'}
当前 beat 角色：{'、'.join(beat.character_names) or '未明确'}
当前 beat 视觉原因：{beat.visual_reason or '未说明'}
当前 beat 角色状态：
{character_state_text}
当前 beat 地点状态：
{location_state_text}
当前 beat 压缩信息：
{compressed_info_text}
""".strip()
    )



def required_people_prompt(visible_characters: list[str]) -> str:
    if not visible_characters:
        return "画面人物：本格不要求出现主要角色，允许环境空镜。"
    if len(visible_characters) == 1:
        return f"画面必须出现人物：{visible_characters[0]}；如果剧情没有其他人在场，可以使用单人构图。"
    return (
        f"画面必须同时出现 {len(visible_characters)} 个可识别人物：{'、'.join(visible_characters)}；"
        "不要漏掉任何一个，不要把多人画成单人，不要新增未列出的主要人物。"
    )



def shot_composition_prompt(panel_type: str, shot_type: str, visible_characters: list[str]) -> str:
    if "特写" in shot_type:
        return f"镜头景别：{shot_type}，聚焦关键道具/手部/屏幕信息，人物可只出现局部，但不要丢失剧情主体。"
    if "远景" in shot_type:
        return f"镜头景别：{shot_type}，优先交代地点、天气、灯光和人物所在位置，人物可以小但空间关系要清楚。"
    if "双人" in shot_type or len(visible_characters) >= 2:
        return f"镜头景别：{shot_type}，使用稳定双人构图，明确人物左右/前后站位和朝向，确保{'、'.join(visible_characters)}都在画面内；只有不会遮挡关键动作和表情时才使用过肩构图。"
    if "近景" in shot_type:
        return f"镜头景别：{shot_type}，突出角色表情、手部动作和情绪反应。"
    if "动作" in shot_type or panel_type == "动作推进":
        return f"镜头景别：{shot_type}，保留动作路径和环境参照，不要裁掉关键动作。"
    return f"镜头景别：{shot_type}，构图服务当前分镜剧情。"



def default_panel_image_prompt(
    style: str,
    panel_type: str,
    original_text_summary: str,
    shot_type: str,
    visible_characters: list[str],
    location: str,
) -> str:
    return (
        f"{style}，{panel_type}，画面表现：{original_text_summary}；"
        f"{shot_composition_prompt(panel_type, shot_type, visible_characters)}"
        f"{required_people_prompt(visible_characters)}地点：{location}；保持连续漫画角色与环境一致。"
    )



def enrich_panel_image_prompt(panel_type: str, shot_type: str, visible_characters: list[str], image_prompt: str) -> str:
    return (
        f"{shot_composition_prompt(panel_type, shot_type, visible_characters)}"
        f"{required_people_prompt(visible_characters)}{image_prompt}"
    )



# 5. 资产参考图生成节点

def character_reference_prompt(
    character: CharacterAsset,
    style: str,
    form: CharacterForm | None = None,
    variant: CharacterVisualVariant | None = None,
    base_variant: CharacterVisualVariant | None = None,
) -> str:
    form_id = form.form_id if form else "F001"
    form_name = form.form_name if form else "基础形态"
    form_type = form.form_type if form else ""
    form_gender = form.gender if form else character.gender
    form_age_appearance = form.age_appearance if form else ""
    form_hair = form.hair if form else character.hair
    form_facial_features = form.facial_features if form else character.facial_features
    form_body_type = form.body_type if form else character.body_type
    form_clothing = form.clothing if form else character.clothing
    form_source_text = form.source_text if form else "单形态角色资产"
    variant_id = variant.variant_id if variant else "V001"
    variant_based_on = variant.based_on_variant_id if variant else "无"
    reference_mode = base_variant is not None
    base_hairstyle = base_variant.hairstyle if base_variant else form_hair
    base_outfit = base_variant.outfit if base_variant else form_clothing
    raw_variant_hairstyle = variant.hairstyle if variant else form_hair
    raw_variant_outfit = variant.outfit if variant else form_clothing
    base_hair_parts = parse_hair_parts(base_hairstyle)
    reference_hair_parts = base_hair_parts if reference_mode else {key: "" for key in HAIR_PART_KEYS}
    reference_outfit = base_outfit if reference_mode else ""
    variant_hair_parts = changed_hair_parts(raw_variant_hairstyle, base_hairstyle, reference_mode)
    variant_outfit = changed_reference_value(raw_variant_outfit, base_outfit, reference_mode)
    variant_source_text = variant.source_text if variant else form_source_text
    base_variant_label = base_variant.variant_id if base_variant else "无"
    task_mode = "有参考图：同一角色的新视觉版本" if reference_mode else "无参考图：建立新角色或基础视觉版本"
    return f"""
你是角色定妆图生成器，依据下面要求生成角色当前视觉版本的全身定妆图，供后续连续漫画创作使用。

固定任务要求：
- 生成纵向 2:3 的当前形态完整全身定妆图，只画一个角色，无对白文字、无多形态对照、无变身过程。
- 必须先读取“任务模式”。无参考图模式用于建立新角色/基础视觉版本；有参考图模式用于同一角色、同一形态的新视觉版本。
- 无参考图模式：只根据“当前形态”和“当前视觉版本”变量建立稳定造型；原文未明确的细节使用简洁中性的常规设计，不添加会变成固定设定的纹身、夸张饰品、额外道具或复杂花纹。
- 有参考图模式：参考图用于锁定角色身份，脸型、五官比例、体型比例、体量感、年龄感、身体结构、肤色/肌肤色调和整体气质必须继承参考图，不得换脸、变成熟、变幼、改变肤色或变成另一个人。
- 有参考图模式下，只允许修改“当前视觉版本服装/覆盖物、头发形态、发色、头部装饰”中明确写出的变化；写“沿用参考图”的项目必须严格沿用参考图。
- 有参考图模式下，如果当前视觉版本提示和参考图/当前形态约束冲突，以参考图和当前形态约束为准；尤其不能改变肤色/肌肤色调、五官、体型和身体比例。
- 只允许使用“当前形态”变量；不得从同一角色其他形态补充五官、头发形态、发色、头部装饰、服装、鞋履、身体比例、鳞片、爪尾或其他结构。
- 当前形态为人形/类人形时，必须按“当前视觉版本服装/覆盖物”里的鞋履结论绘制：写“未穿鞋”则画赤脚/未穿鞋；写“穿鞋”则画与服装、身份、场合匹配的鞋。
- 当前形态为非人形/生物形态时，不要套用人类服装、鞋履或人类站姿；除非变量明确写出披甲、饰物、覆盖物或衣物，否则不添加衣服、鞋子、配饰或道具。

上下文变量：
- 风格：{style}
- 任务模式：{task_mode}
- 角色ID：{character.character_id}
- 姓名：{character.name}
- 角色类型：{character.role_type}
- 形态ID：{form_id}
- 形态名称：{form_name}
- 形态类型：{form_type or "原文未明确"}
- 当前形态性别：{form_gender or "原文未明确"}
- 当前形态年龄感：{form_age_appearance or "原文未明确"}
- 当前形态头发信息：{format_hair_parts(parse_hair_parts(form_hair), "原文未明确")}
- 当前形态五官/头脸/眼睛特征：{form_facial_features or "原文未明确"}
- 当前形态身材体型/身体结构/体量感：{form_body_type or "原文未明确"}
- 视觉版本ID：{variant_id or "V001"}
- 基于版本：{variant_based_on or "无"}
- 参考来源版本：{base_variant_label}
- 参考来源版本服装/覆盖物：{reference_outfit or "无"}
- 参考来源版本头发形态：{reference_hair_parts.get("头发形态") or "无"}
- 参考来源版本发色：{reference_hair_parts.get("发色") or "无"}
- 参考来源版本头部装饰：{reference_hair_parts.get("头部装饰") or "无"}
- 当前视觉版本服装/覆盖物：{variant_outfit or "无"}
- 当前视觉版本头发形态：{variant_hair_parts.get("头发形态") or "无"}
- 当前视觉版本发色：{variant_hair_parts.get("发色") or "无"}
- 当前视觉版本头部装饰：{variant_hair_parts.get("头部装饰") or "无"}
- 当前形态依据：{form_source_text or "原文未明确"}
- 当前视觉版本依据：{variant_source_text or "原文未明确"}

画面要求：
- 当前形态为人形/类人形时，画面为正面自然站姿，身体完整展示，四肢不要被裁切。
- 当前形态为非人形/生物形态时，完整展示当前生物形态的头部、躯干、四肢/爪、尾部/翼等当前形态明确部位，身体不要被裁切，并使用适合该形态的自然静态姿态。
- 中性表情，自然站姿，不做夸张动作，不加入剧情互动。
- 造型必须清晰、稳定、易识别，重点锁定角色识别度、体型、当前视觉版本服装、头发形态、发色、头部装饰和整体气质，同时保证脸部清晰可辨。
- 成年人形/类人形角色的服装可在不改变“当前视觉版本服装/覆盖物”事实的前提下，强化合规的服装审美表现：修身剪裁、清晰腰线、肩颈/锁骨/手臂/腿部等非私密部位的适度露出、柔和身体曲线、精致材质和层次；整体应是漂亮、灵动、略带成人服装设计感的漫画定妆，而不是儿童化、臃肿或过度保守。
- 肤色/肌肤色调必须严格遵守“当前形态身材体型/身体结构/体量感”：{form_body_type or "原文未明确"}。如果写有雪白、苍白、白皙、牛奶般等肤色描述，必须保持这种肤色，不得因服装、环境、光线或风格自动改成偏黄、偏棕、古铜、小麦色或晒黑质感。
- 背景使用纯色或极简背景，避免复杂环境、装饰物、道具堆砌。
- 身体隐私硬约束：女性角色不得暴露乳头、下体私密区域、屁股、臀部或大腿根部；这些部位必须由不透明衣物、头发、姿态或构图完整遮挡，不能裸露、半裸露、若隐若现、透视显轮廓，也不能作为画面焦点。
- 大腿允许适度露出，但露肤边界不能上延到大腿根部；不得出现裙底、走光、臀下缘、臀沟、丁字裤式露臀、高开衩露臀、低机位仰拍裙摆、从下方或两腿之间取景。
- 胳膊、腿部、肩颈、锁骨、胸部上缘、腰、肚子、腹部属于非隐私部位，可以在符合角色年龄感和服装设定的前提下适度露出。
- 如果原文、资产描述或当前视觉版本提示含有擦边、暴露、透视、贴身显轮廓、臀部/胸部/胯部凝视等表达，角色图片生成时必须改写为安全服装和安全构图。
- 如果当前形态年龄感是幼年、少年、少女、未成年、孩子、儿童或不明确偏低龄，必须使用完全非性感化服装设计：正常覆盖、不得强调胸腰臀腿曲线，不得使用成人化暴露剪裁。
- 男性人形，上半身允许裸露，但是下半身隐私部分不允许裸露，也不允许下半身隐私部分的透视轮廓。

禁止项：
- 禁止姓名标签、设定文字、水印、签名、多角色同框、多姿势设定表。
- 禁止把临时状态画成长期设定，例如染血、湿透、破损、受伤、灰尘、凌乱，除非当前视觉版本变量明确要求。
""".strip()



def location_hierarchy_prompt(location: LocationAsset) -> str:
    hierarchy = location.location_hierarchy.strip()
    if not hierarchy:
        return ""
    return f"地点层级关系：{hierarchy}。"



def location_source_context(location: LocationAsset) -> str:
    source_text = location.source_text.strip()
    if not source_text:
        return ""
    return f"原文依据：{source_text}。"



def location_stable_elements_context(location: LocationAsset) -> str:
    elements = [item.strip() for item in location.stable_elements if item.strip()]
    if not elements:
        return ""
    return f"地点内稳定资产：{'、'.join(elements[:12])}。"



def location_reference_prompt(location: LocationAsset, style: str, locations: list[LocationAsset] | None = None) -> str:
    stable_elements = "、".join(item.strip() for item in location.stable_elements if item.strip()) or "无"
    return f"""
你是地点背景参考图生成器，依据下面要求生成当前地点的基础背景参考图，供后续连续漫画创作使用。

固定任务要求：
- 画幅要求竖向 2:3 构图，无人物，无对白文字。
- 这是当前地点自己的基础参考图，不是最终分镜成图。
- 必须锁定当前地点的稳定空间布局、主色调、材质、核心区域、固定背景元素和主要道具位置。
- 只允许使用“当前地点变量”中的信息，不要从其他地点补充独立布局。
- 地点层级关系只作为空间语境，不要把其他地点画成当前图主体。
- 原文依据只用于证明地点和视觉锚点，不要把剧情动作、人物状态或临时事件画成稳定资产。
- 时间、光线、天气、门窗开合、现场状态、人群密度、临时道具等可变内容不要锁死为地点基础设定，除非它们是当前地点长期成立的固定视觉特征。

上下文变量：
- 风格：{style}
- 地点ID：{location.location_id}
- 地点名称：{location.name}
- 稳定视觉锚点：{location.visual_anchor or "原文未明确"}
- 地点内稳定资产/固定区域/核心道具：{stable_elements}
- 地点层级关系：{location.location_hierarchy or "无"}
- 原文依据：{location.source_text or "原文未明确"}

画面要求：
- 画面主体必须是“地点名称”对应的当前地点。
- 清楚表现稳定空间布局和可复用背景结构，让后续分镜能从不同镜头角度延续同一地点。
- 如果地点内稳定资产/固定区域/核心道具不为“无”，应尽量在画面中自然呈现这些长期存在的元素。
- 如果地点层级关系说明当前地点位于某个大空间内，只表现必要的边界、入口、窗外/门外提示或空间语境，不要把上级地点画成主体。
- 如果当前地点是外层地点，允许表现它包含的已提取内部空间入口、方向或区域关系，但不要把内部空间画成当前图主体。
- 背景应干净、清晰、可识别，避免过度复杂装饰压过空间结构。

禁止项：
- 禁止人物、对白文字、水印、签名、漫画分格、多地点拼贴。
- 禁止把临时剧情状态画成长期设定，例如燃烧、爆炸、坍塌、血迹、战斗中、警报闪烁、临时屏障，除非稳定视觉锚点明确说明它是地点长期固定特征。
- 禁止新增原文依据和当前地点变量中没有依据的标志性建筑、复杂机关、特殊符号、夸张装饰或额外核心道具。
""".strip()



# 6. 最终分镜图片生成节点

def panel_image_generation_prompt(
    style: str,
    panel_id: str,
    beat_id: str,
    shot_type: str,
    location: str,
    environment_constraints: str,
    people_instruction: str,
    character_asset_constraints: str,
    skin_tone_constraints: str,
    panel_display_texts: str,
    reference_image_map: str,
    visual_prompt: str,
) -> str:
    reference_image_map = reference_image_map or "无"
    return f"""
你是漫画分镜图片生成器，依据下面要求生成最终的分镜图片。

一、任务目标
- 生成一张单格漫画画面，画幅 3:4，只有一个完整镜头。
- 严禁生成漫画页、拼贴页、连续横条、多分镜、多宫格、分隔线、黑色格线或多个重复镜头。
- 必须严格执行“上下文变量”中的景别。
- 必须生成完整单格漫画成图。
- 除“当前格文字”列出的 text 内容外，禁止添加额外中文、英文、符号文字、水印或签名。
- 画面涉及人物、服装、动作、构图时，`plot_content` / `image_prompt` 里出现的任何可能导致色情化、走光、透视、贴身、低机位、裙底、胯部、胸臀部特写的表达，都必须改写成保守、平视、正侧面或三分之二侧面的安全构图。
- 身体隐私硬约束：女性角色不得暴露乳头、下体私密区域、屁股、臀部或大腿根部；这些部位必须由不透明衣物、头发、姿态或构图完整遮挡，不能裸露、半裸露、若隐若现、透视显轮廓，也不能作为画面焦点。
- 大腿允许适度露出，但露肤边界不能上延到大腿根部；不得出现裙底、走光、臀下缘、臀沟、丁字裤式露臀、高开衩露臀、低机位仰拍裙摆、从下方或两腿之间取景。
- 胳膊、腿部、肩颈、锁骨、胸部上缘、腰、肚子、腹部属于非隐私部位，可以在符合角色年龄感和服装设定的前提下适度露出。
- 如果原文、资产描述或分镜提示含有擦边、暴露、透视、贴身显轮廓、臀部/胸部/胯部凝视等表达，分镜图片生成时必须改写为安全服装和安全构图。
- 男性人形时，上半身允许裸露，但是下半身隐私部分不允许裸露，也不允许下半身隐私部分的透视轮廓。

二、上下文变量
- 风格：{style}
- 分镜ID：{panel_id}
- Beat ID：{beat_id}
- 景别：{shot_type}
- 当前地点：{location or "原文未明确"}
- 环境硬约束：{environment_constraints or "无"}
- 人物硬约束：{people_instruction}
- 当前角色资产约束：{character_asset_constraints or "无"}
- 角色肤色硬约束：{skin_tone_constraints or "无"}
- 当前格文字：
{panel_display_texts or "无"}
- 参考图对应关系：
{reference_image_map}

三、画面内容
- 主要依据下面的 LLM分镜画面提示生成画面动作、构图、氛围、剧情内容和连续性。
- 如果 LLM分镜画面提示涉及手、拥抱、搀扶、捧脸、亲吻、抓握、推拉、递接、持物等近身动作，必须根据人物站位、朝向、前后景关系和镜头视角判断左右手与接触位置；严格遵循人体结构、肢体可达范围、手指、手掌姿态和物理接触逻辑，关键接触点不能被肩膀、头发、衣袖、气泡或前景人物遮挡；不要画出反关节、错手、断手、多手、多手指、穿模、悬空接触或不可能的肢体遮挡。
- LLM分镜画面提示：
{visual_prompt or "无"}

四、参考图规则
- 如果提供了角色参考图，必须严格参考对应角色的脸型、五官、发型、体型、肤色/肌肤色调、穿着服装和整体气质。
- 当前角色资产约束与角色参考图共同锁定人物外观；如果 LLM分镜画面提示与资产约束冲突，以当前角色资产约束和参考图为准，尤其不能改变肤色/肌肤色调、五官、发型、服装和体型。
- “角色肤色硬约束”优先级高于 LLM分镜画面提示和环境氛围；如果这里列出角色肤色，必须按该角色逐一执行。
- 角色固有肤色/肌肤色调是身份连续性约束：如果当前角色资产约束写有雪白、苍白、白皙、牛奶般等肤色描述，必须保持该肤色；环境光、阴影、森林/荒野氛围、服装颜色或画风只能影响受光明暗，不得把固有肤色改成偏黄、偏棕、古铜、小麦色或晒黑质感。
- 如果提供了地点参考图，必须严格参考地点布局、核心环境元素和空间关系，但是允许因为拍摄镜头角度的不同而有所变化。
- 必须按“参考图对应关系”使用参考图，不要混淆不同角色，也不要把地点参考图当成人物参考图。

五、文字绘制规则
- 如果“当前格文字”为“无”，不要绘制任何文字、气泡、旁白框、音效字、水印或签名。
- 如果“当前格文字”不为空，只能绘制当前格文字里每条 text 的内容，不要绘制 speaker、text_type、placement_hint、角色名、冒号、说明性前缀或编号等，不得新增、改写、漏写文字。
- text_type=dialogue 时，文字放在 speaker 附近的对话气泡里，气泡尾巴指向 speaker，使用标准漫画对白气泡，白底、黑色线框、黑色清晰字体。
- text_type=monologue 时，文字放在 speaker 附近，不要画成旁白，使用内心独白框或思考气泡，白底、黑色线框、黑色清晰字体；若使用内心独白框则不要画气泡尾巴，若使用思考气泡则要画气泡尾巴并且气泡尾巴指向 speaker。
- text_type=narration 时，文字放在画面边缘、环境空白区或 placement_hint 指定区域，不要用气泡尾巴指向人物，只绘制文字本身，不要气泡、不要旁白框、不要矩形底框、不要色块背景，字体颜色必须根据文字所在区域背景自动选择高对比颜色，暗背景使用白色/浅色字体颜色，亮背景使用黑色/深色字体颜色。
- text_type=sfx 时，文字贴近动作、声源、speaker 或 placement_hint，只绘制音效字本身，不要气泡、不要旁白框、不要矩形底框、不要色块背景，可用加粗、描边、倾斜、动态排版，根据背景颜色选择合适的字体颜色。
- text_type=screen_text 时，文字贴合屏幕、手机、招牌、公告或广告牌表面透视；不要画成对白气泡、旁白框或漂浮字幕。
- placement_hint 是布局参考，不是必须照抄到画面里的文字。
- 所有文字必须采用简体中文字体，不得采用繁体中文字体。
- 字体大小必须根据当前画面构图、可用留白和文字数量自适应，保持适中清晰；不要过大压住主体，也不要过小导致不可读。
- 文字必须清晰、准确、可读，不得错字、乱码、镜像文字或额外文字。
- 文字不得遮挡人物脸部、眼睛、嘴、手部动作、关键道具和主体动作。

六、冲突处理
- 人物、地点、景别、当前格文字和参考图对应关系以“上下文变量”为硬约束。
- 主要依据下面的 LLM分镜画面提示生成画面动作、镜头角度、构图、氛围、剧情内容和连续性。
- 如果 LLM分镜画面提示中残留透视、贴身显轮廓、走光、裙底、低机位仰拍裙摆、身体敏感区域特写或其他擦边描述，必须忽略风险描述，改为不透明、非贴身、足量覆盖、平视或正侧面安全构图。
- 允许镜头角度、景别内构图细节和人物站位轻微变化，但不得改变核心人物、地点、文字和主要动作。
""".strip()
