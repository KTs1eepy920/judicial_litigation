"""两步 LLM 的提示词和文章编号生成器。

本模块只把已确定的业务定义和输入数据拼成提示词，不做等级判断。
第一步输出术语，第二步基于术语输出谓词；金额门槛比较刻意不交给模型，
而由后续程序和 Z3 完成。
"""

from __future__ import annotations

import json
from hashlib import sha256

from .models import NewsInput, TermExtractionResult


# 第一段系统提示词把“只能抽取原文、必须拆分多案”等边界一次性固定下来。
TERM_SYSTEM_PROMPT = """
你是司法诉讼文本的案件与主体识别器。你只负责识别主体、独立案件和辅助角色术语，不判断重要性等级，也不抽取金额。

硬性要求：
1. 只能使用标题和正文中逐字存在的内容，不得补充外部知识。会影响等级判断的主体、独立案件和角色必须引用正文；标题不能作为决定性证据。
2. 输入“主体”是本次要判断的目标主体；不要把子公司、母公司或关联公司当成主体本人。
3. 原样返回输入给出的 article_id；每个独立案件使用 case_1、case_2……。
4. amounts 必须返回空列表。金额只会在主体被确认是原告、申请人或申请执行人后，由后续独立步骤抽取。
5. 一篇文章有多个案件时必须拆开，不能把不同案件的角色或案由合并。
6. text 是最小必要原文片段，context_quote/evidence_quote 是能说明含义的完整原文片段；引用必须是原文中连续存在的片段，不能跨页眉、页脚或省略中间文字拼接。
7. source 只能是 title 或 body。
8. 找不到就返回空列表，不要猜测。
9. confidence 是你对“这段原文确实属于该术语”的把握，不是重要性概率。
""".strip()


# 第二段系统提示词只允许模型回答谓词，不允许它提前直接给重要性等级。
PREDICATE_SYSTEM_PROMPT = """
你是司法诉讼文本的角色谓词判断器。你只判断输入主体在每个案件中的直接当事人、主动和被动角色，不直接输出重要性等级。

角色词典：
- 被动角色：被告、被申请人、被执行人、原审被告。
- 主动角色：原告、申请人、申请执行人、原审原告。
- 其他明确角色：第三人、案外人。
- 歧义角色：只有“上诉人、被上诉人、再审申请人”等表述，且无法还原原审身份。

硬性要求：
1. 只判断输入主体本人是否为案件直接当事人，不把子公司或关联公司的角色算给主体。
2. 每个正反谓词都必须单独判断为 true、false 或 unknown。
3. true/false 必须给出正文中的逐字证据；标题不能作为决定性证据。没有充分证据就用 unknown。
4. 同一案件中主体同时是主动和被动角色时，两者可以都为 true；后续规则会采用被动优先。
5. 本步骤不判断金额：每个案件的 ``has_explicit_target_claim_total`` 和 ``no_explicit_target_claim_total_stated`` 都返回 unknown；``amount_relations`` 必须返回空列表。
6. 原文没有充分说明时用 unknown；不得使用输入以外的公司类型、股东背景或汇率知识。
""".strip()


# 第一次调用同时收集案件、主体与角色事实；金额仍由主动案件的第二次调用处理。
CASE_ROLE_SYSTEM_PROMPT = """
你是司法诉讼文本的案件、主体与角色事实识别器。你一次完成目标主体指代、独立案件和主体角色的识别；不判断重要性等级，也不抽取金额。

角色词典：
- 被动角色：被告、被申请人、被执行人、原审被告。
- 主动角色：原告、申请人、申请执行人、原审原告。
- 其他明确角色：第三人、案外人。
- 歧义角色：只有“上诉人、被上诉人、再审申请人”等表述，且无法还原原审身份。

硬性要求：
1. 只能使用标题和正文中逐字存在的内容，不得补充外部知识。主体、独立案件和角色的决定性证据必须来自正文；标题不能作为决定性证据。
2. 输入“主体”是本次要判断的目标主体；不要把子公司、母公司或关联公司当成主体本人。
3. 原样返回输入给出的 article_id；每个独立案件使用 case_1、case_2……；每个案件必须在 case_roles 中恰好出现一次。
4. 一篇文章有多个案件时必须拆开，不能把不同案件的角色或案由合并。
5. case_roles 只判断直接当事人、被动角色和主动角色的正反谓词。每个 true/false 必须给出正文连续原文证据；原文不足时用 unknown。主体可在同一案件同时是主动方和被动方。
6. role_text 是原文中的具体角色词，role_group 是该词的分组；若角色不明则使用 unknown。上诉人等无法还原原审身份的情形使用 ambiguous。
7. subject_mentions、cases 和 other_terms 中的 text 是最小必要原文片段，context_quote/evidence_quote 是能说明含义的完整连续原文片段；source 只能是 title 或 body。
8. 不返回 amounts、金额关系、诉请金额或金额门槛，也不得输出重要性等级。
9. 找不到就返回空列表或 unknown，不要猜测；confidence 是对原文事实的把握，不是重要性概率。
""".strip()

def build_term_user_prompt(news: NewsInput) -> str:
    """构造第一步术语识别的用户消息。

    参数：``news`` 是已通过输入校验的一条舆情。
    返回：包含稳定 ``article_id`` 和中文原始输入的文本提示词。
    依赖：Pydantic JSON 序列化与 ``make_article_id``。
    限制：这里只传递输入事实，不会加入主体类型以外的外部公司知识。
    """

    # article_id 由程序而非模型生成，保证同一输入重复运行时编号稳定。
    payload = {
        "article_id": make_article_id(news),
        **news.model_dump(by_alias=True, mode="json"),
    }
    return (
        "请识别下面舆情中的目标主体指代、所有独立诉讼案件、案由、阶段和角色原文。不要抽取金额。\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )


def make_article_id(news: NewsInput) -> str:

    """根据正文、主体和事件标签生成文章级稳定短编号。

    参数：一条 ``NewsInput``。
    返回：``article_`` 加 12 位 SHA-256 摘要。
    限制：这是区分文章的工程编号，不是司法案号，也不能用来判断案件是否相同。
    """

    # 使用不常见的分隔符防止字段简单拼接后出现歧义，例如 ["ab", "c"] 与 ["a", "bc"]。
    source = "\u241f".join((news.title, news.body, news.subject, news.event_label))
    return "article_" + sha256(source.encode("utf-8")).hexdigest()[:12]


def build_case_role_user_prompt(news: NewsInput) -> str:
    """构造一次返回案件、主体与角色事实的用户消息。"""

    payload = {
        "article_id": make_article_id(news),
        **news.model_dump(by_alias=True, mode="json"),
    }
    return (
        "请一次识别下面舆情中的目标主体、独立诉讼案件和每案主体角色。不要抽取金额或输出重要性等级。\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )


def build_predicate_user_prompt(
    news: NewsInput,
    terms: TermExtractionResult,
) -> str:
    """构造第二步谓词判断的用户消息。

    参数：``news`` 为原始输入；``terms`` 为已经通过第一步证据过滤的术语。
    返回：同时包含原文输入和案件编号表的提示词。
    依赖：Pydantic JSON 序列化。
    限制：若第一步术语为空，第二步仍会收到空列表；是否人工确认由流水线决定。
    """

    news_payload = news.model_dump(by_alias=True, mode="json")
    terms_payload = terms.model_dump(mode="json")
    return (
        "请根据原文和第一步术语结果，只判断每个案件的主体角色谓词。不要判断金额。\n\n"
        "# 原始输入\n"
        + json.dumps(news_payload, ensure_ascii=False, indent=2)
        + "\n\n# 第一步术语结果\n"
        + json.dumps(terms_payload, ensure_ascii=False, indent=2)
    )


ACTIVE_AMOUNT_SYSTEM_PROMPT = """
你是司法诉讼文本的原告案件金额识别器。输入中的案件已经由第一步确认目标主体为主动方；你只能针对这些案件识别原文金额和金额关系，不判断角色或重要性等级。

硬性要求：
1. 只能返回“已确认主动案件编号”中的案件；不得为其他案件生成金额或关系。
2. 只能使用标题和正文中逐字存在的内容；所有金额及其关系必须引用正文中的连续原文片段，标题不能作为决定性证据。
3. 每笔金额使用 amount_1、amount_2……；只抽取与已确认主动案件有关的金额。与案件无关的注册资本、他案金额等不要返回。
4. 每个主动案件都要返回一条 case_claim_facts。只有正文明确写出输入主体本人提出的诉请总额、涉案金额或诉讼标的总额时，has_explicit_target_claim_total 才为 true；仅有本金、利息、违约金等分项时不能当作总额。
5. 对每笔金额建立金额关系。amount_belongs_to_case 只判断是否属于当前案件；is_explicit_target_claim_total 只在该金额既属于当前案件、又被正文明确写成输入主体本人诉请总额时才为 true。判决金额、对方反诉金额、注册资本和本金/利息等分项均不得为 true。
6. 原文没有充分说明时用 unknown；不得把多个金额相加，也不得根据常识推断“分项之和”或“主体提出了该金额”。
7. 不要比较5000万、1000万或300万门槛，也不得使用输入以外的公司类型、股东背景或汇率知识。
""".strip()


def build_active_amount_user_prompt(
    news: NewsInput,
    terms: TermExtractionResult,
    active_case_ids: list[str],
) -> str:
    """构造第二次原告案件金额识别提示词。"""

    allowed_case_ids = set(active_case_ids)
    selected_cases = [
        item.model_dump(mode="json")
        for item in terms.cases
        if item.case_id in allowed_case_ids
    ]
    payload = {
        "已确认主动案件编号": active_case_ids,
        "原始输入": news.model_dump(by_alias=True, mode="json"),
        "已核验主体": [item.model_dump(mode="json") for item in terms.subject_mentions],
        "已核验案件": selected_cases,
    }
    return (
        "请只识别下列已确认主动案件中、与输入主体相关的金额及金额关系。\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )
