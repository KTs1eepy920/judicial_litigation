"""司法诉讼舆情重要性判定——教学合并版。

这是一个供零基础学习者从上到下阅读的独立脚本。它把正式项目中分散在
models、prompts、llm、evidence、money、logic、pipeline 和单条运行入口
模块里的代码，按照真实数据流合并到一个文件中。

重要说明：
1. 本文件用于教学阅读和单条舆情演示。
2. 正式维护仍以 src/judicial_litigation 多文件版本为准。
3. 本文件不会被正式多文件版本自动调用，因此不会改变原项目运行结果。
4. 每个类和函数前都有“类卡”或“函数卡”；函数内部只注释关键转折。

推荐阅读顺序：
输入数据盒子 → 提示词 → 模型调用 → 证据校验 → 金额处理 → Z3规则
→ 总流水线 → 单条运行。

单条运行：
    .venv/bin/python teaching/司法诉讼重要性_教学合并版.py examples/input_judicial.json

保存调试轨迹：
    .venv/bin/python teaching/司法诉讼重要性_教学合并版.py examples/input_judicial.json \
        --debug-output trace.json

批量评测只使用 experiments/run_evaluation.py；教学合并版不再提供 --evaluate。
"""

from __future__ import annotations

# =============================================================================
# 第1部分：输入、输出和中间数据盒子
#
# 阅读方法：先看类卡/函数卡，再看函数开头的详细说明；函数内部只关注关键转折。
# =============================================================================

from enum import Enum
from pydantic import BaseModel, ConfigDict, Field, model_validator


# 【类卡｜数据模型｜认识即可】ChineseModel
# 作用：对外中文 JSON 模型的共同配置。
class ChineseModel(BaseModel):
    """对外中文 JSON 模型的共同配置。

    功能：允许同时按英文属性名和中文别名传值，并拒绝未定义字段。
    依赖：Pydantic v2。
    限制：默认会去掉字符串首尾空格；需要保留原始标签文本的模型会在自身
    类内覆盖这个默认值。
    """

    model_config = ConfigDict(
        populate_by_name=True,
        extra="forbid",
        str_strip_whitespace=True,
    )


# 【类卡｜数据模型｜认识即可】SubjectType
# 作用：输入主体的权威分类，决定主动角色案件使用哪条金额门槛。
class SubjectType(str, Enum):
    """输入主体的权威分类，决定主动角色案件使用哪条金额门槛。"""

    FINANCIAL = "金融机构"
    INDUSTRIAL = "产业公司"


# 【类卡｜数据模型｜认识即可】ShareholderBackground
# 作用：产业公司的权威股东背景；金融机构可不提供此字段。
class ShareholderBackground(str, Enum):
    """产业公司的权威股东背景；金融机构可不提供此字段。"""

    STATE_OWNED = "国有企业"
    PRIVATE = "民营企业"


# 【类卡｜数据模型｜认识即可】ImportanceValue
# 作用：公开结果允许出现的全部重要性状态。
class ImportanceValue(str, Enum):
    """公开结果允许出现的全部重要性状态。

    当前司法模块只自动产生等级 2、3；非司法标签和事实不完整分别使用
    两种文字状态，避免把未知事实误判为低等级。
    """

    LEVEL_2 = "2"
    LEVEL_3 = "3"
    NO_RULE = "无对应事件规则"
    NEEDS_REVIEW = "需人工确认"


# 【类卡｜数据模型｜建议重点阅读】NewsInput
# 作用：一条待判定舆情的输入模型。
class NewsInput(ChineseModel):
    """一条待判定舆情的输入模型。

    参数字段：标题、正文、主体、事件标签、主体类型、股东背景。
    输出：校验完成后可供流水线使用的对象。
    依赖：``SubjectType`` 和 ``ShareholderBackground`` 枚举。
    限制：标题和正文至少一个非空；主体和事件标签不能只包含空格。产业公司
    缺少股东背景不会在这里报错，而是由业务流程返回“需人工确认”。
    """

    model_config = ConfigDict(
        populate_by_name=True,
        extra="forbid",
        str_strip_whitespace=False,
    )

    title: str = Field(default="", alias="标题")
    body: str = Field(default="", alias="正文")
    subject: str = Field(alias="主体", min_length=1)
    event_label: str = Field(alias="事件标签", min_length=1)
    subject_type: SubjectType | None = Field(default=None, alias="主体类型")
    shareholder_background: ShareholderBackground | None = Field(
        default=None,
        alias="股东背景",
    )

    # 【函数卡｜数据模型｜辅助函数，可后读】title_or_body_must_exist
    # 作用：检查最基本的输入完整性。
    @model_validator(mode="after")
    def title_or_body_must_exist(self) -> "NewsInput":
        """检查最基本的输入完整性。

        返回：通过校验的 ``self``。
        异常：没有文本、主体为空或事件标签为空时抛出 ``ValueError``，CLI 会
        把它转换为“输入校验失败”。
        """

        if not self.title.strip() and not self.body.strip():
            raise ValueError("标题和正文至少要有一个非空")
        if not self.subject.strip():
            raise ValueError("主体不能为空")
        if not self.event_label.strip():
            raise ValueError("事件标签不能为空")
        return self

    # 【函数卡｜数据模型｜辅助函数，可后读】normalized_event_label
    # 作用：返回去掉首尾空格后的事件标签，专供“是否司法诉讼”精确比较。
    @property
    def normalized_event_label(self) -> str:
        """返回去掉首尾空格后的事件标签，专供“是否司法诉讼”精确比较。

        对外输出仍保留 ``event_label`` 原文本，避免无意改写用户输入。
        """

        return self.event_label.strip()


# 【类卡｜数据模型｜建议重点阅读】FinalOutput
# 作用：对业务人员公开的四字段结果。
class FinalOutput(ChineseModel):
    """对业务人员公开的四字段结果。

    该模型刻意不包含中间谓词、金额过程和技术堆栈；这些信息只进入
    ``PipelineTrace``，以保证公开输出稳定且易于消费。
    """

    model_config = ConfigDict(
        populate_by_name=True,
        extra="forbid",
        str_strip_whitespace=False,
    )

    event_label: str = Field(alias="事件标签")
    importance_level: ImportanceValue = Field(alias="重要性等级")
    summary: str = Field(alias="舆情摘要")
    reason: str = Field(alias="判断理由")


# 【类卡｜数据模型｜认识即可】EvidenceSource
# 作用：一段证据来自标题还是正文，用于逐字回查。
class EvidenceSource(str, Enum):
    """一段证据来自标题还是正文，用于逐字回查。"""

    TITLE = "title"
    BODY = "body"


# 【类卡｜数据模型｜认识即可】TermType
# 作用：第一步 LLM 可以抽取的术语类别。
class TermType(str, Enum):
    """第一步 LLM 可以抽取的术语类别。"""

    SUBJECT = "subject"
    CASE = "litigation_case"
    AMOUNT = "amount"
    CASE_CAUSE = "case_cause"
    STAGE = "stage"
    ROLE = "role"
    OTHER = "other"


# 【类卡｜数据模型｜认识即可】TermMention
# 作用：主体、案由、阶段或角色等普通术语的一条原文记录。
class TermMention(BaseModel):
    """主体、案由、阶段或角色等普通术语的一条原文记录。

    ``case_id`` 为 ``None`` 表示该术语属于整篇文章，而非某一个具体案件。
    ``text`` 必须是最小原文片段，``context_quote`` 则是用于人工核对的较完整
    上下文；两者都会在下一步做逐字检查。
    """

    mention_id: str = Field(min_length=1)
    term_type: TermType
    case_id: str | None
    text: str = Field(min_length=1)
    source: EvidenceSource
    context_quote: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    explanation: str = Field(min_length=1)


# 【类卡｜数据模型｜认识即可】CaseMention
# 作用：第一步识别出的一个独立诉讼案件。
class CaseMention(BaseModel):
    """第一步识别出的一个独立诉讼案件。

    ``case_id`` 只能使用 ``case_数字`` 格式。同一文章的案件必须分开编号，
    后续金额归属和 Z3 核验才能避免跨案混算。
    """

    case_id: str = Field(pattern=r"^case_[0-9]+$")
    text: str = Field(min_length=1)
    source: EvidenceSource
    evidence_quote: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    explanation: str = Field(min_length=1)


# 【类卡｜数据模型｜认识即可】AmountMention
# 作用：第一步识别出的一个原文金额，不等于它已经可用于门槛判断。
class AmountMention(BaseModel):
    """第一步识别出的一个原文金额，不等于它已经可用于门槛判断。

    ``amount_id`` 是原文金额的可追溯索引：一篇新闻可能同时出现诉请、判决、
    注册资本和其他案件金额，第二步必须能精确指出在核验哪一笔。金额是否属于
    当前案件、是否为输入主体本人的明确诉请总额，要到 ``AmountRelation`` 中
    确认；本对象只保存原文和可回查证据。
    """

    amount_id: str = Field(pattern=r"^amount_[0-9]+$")
    text: str = Field(min_length=1)
    source: EvidenceSource
    context_quote: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    explanation: str = Field(min_length=1)


# 【类卡｜数据模型｜建议重点阅读】TermExtractionResult
# 作用：第一步“术语/实体识别”的结构化输出。
class TermExtractionResult(BaseModel):
    """第一步“术语/实体识别”的结构化输出。

    ``article_id`` 由程序根据输入生成；案件、金额、普通术语各自使用唯一编号。
    验证器会拒绝同类编号重复的结果，防止不同案件或金额在后续串线。
    """

    article_id: str = Field(pattern=r"^article_[0-9a-f]{12}$")
    subject_mentions: list[TermMention]
    cases: list[CaseMention]
    amounts: list[AmountMention]
    other_terms: list[TermMention]

    # 【函数卡｜数据模型｜辅助函数，可后读】ids_must_be_unique
    # 作用：检查案件、金额和普通术语编号在各自集合内不重复。
    @model_validator(mode="after")
    def ids_must_be_unique(self) -> "TermExtractionResult":
        """检查案件、金额和普通术语编号在各自集合内不重复。"""

        case_ids = [item.case_id for item in self.cases]
        amount_ids = [item.amount_id for item in self.amounts]
        mention_ids = [item.mention_id for item in self.subject_mentions + self.other_terms]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("case_id 必须唯一")
        if len(amount_ids) != len(set(amount_ids)):
            raise ValueError("amount_id 必须唯一")
        if len(mention_ids) != len(set(mention_ids)):
            raise ValueError("mention_id 必须唯一")
        return self


# 【类卡｜数据模型｜认识即可】TruthValue
# 作用：开放世界下的三值事实：真、假、原文不足以判断。
class TruthValue(str, Enum):
    """开放世界下的三值事实：真、假、原文不足以判断。"""

    TRUE = "true"
    FALSE = "false"
    UNKNOWN = "unknown"


# 【类卡｜数据模型｜认识即可】PredicateValue
# 作用：一个预定义谓词及其证据。
class PredicateValue(BaseModel):
    """一个预定义谓词及其证据。

    ``unknown`` 可以没有证据；``true`` 和 ``false`` 则必须给出可定位到标题或
    正文的证据。注意：false 表示“原文证明不成立”，不是“原文没提到”。
    """

    value: TruthValue
    evidence_quote: str | None
    source: EvidenceSource | None
    confidence: float = Field(ge=0.0, le=1.0)
    explanation: str = Field(min_length=1)

    # 【函数卡｜数据模型｜辅助函数，可后读】known_value_needs_evidence
    # 作用：强制已判断真假的谓词附带证据来源，阻止无依据自动定级。
    @model_validator(mode="after")
    def known_value_needs_evidence(self) -> "PredicateValue":
        """强制已判断真假的谓词附带证据来源，阻止无依据自动定级。"""

        if self.value != TruthValue.UNKNOWN:
            if not self.evidence_quote or self.source is None:
                raise ValueError("true/false 谓词必须提供原文证据和来源")
        return self


# 【类卡｜数据模型｜认识即可】RoleGroup
# 作用：LLM 对角色原文的初步分组；最终角色仍需正反谓词共同核验。
class RoleGroup(str, Enum):
    """LLM 对角色原文的初步分组；最终角色仍需正反谓词共同核验。"""

    PASSIVE = "passive"
    ACTIVE = "active"
    OTHER = "other"
    AMBIGUOUS = "ambiguous"
    UNKNOWN = "unknown"


# 【类卡｜数据模型｜认识即可】CasePredicateSet
# 作用：一个案件的互补谓词集合。
class CasePredicateSet(BaseModel):
    """一个案件的互补谓词集合。

    每个肯定谓词都配有否定谓词，例如 ``is_passive_party`` 与
    ``is_not_passive_party``。这种设计能把“明确不是”和“尚不清楚”区分开。
    """

    case_id: str
    role_text: str | None
    role_group: RoleGroup
    is_direct_party: PredicateValue
    is_not_direct_party: PredicateValue
    is_passive_party: PredicateValue
    is_not_passive_party: PredicateValue
    is_active_party: PredicateValue
    is_not_active_party: PredicateValue
    has_explicit_target_claim_total: PredicateValue
    no_explicit_target_claim_total_stated: PredicateValue


# 【类卡｜数据模型｜认识即可】AmountRelation
# 作用：第二步给出的“金额—案件”归属关系。
class AmountRelation(BaseModel):
    """第二步给出的“金额—案件”归属关系。

    只有“属于当前案件”及“正文明确写出它是输入主体本人的诉请总额”两组谓词
    都成立时，金额模块才会使用这条记录。本金、利息、违约金等分项一律不相加。
    """

    case_id: str
    amount_id: str
    amount_belongs_to_case: PredicateValue
    amount_does_not_belong_to_case: PredicateValue
    is_explicit_target_claim_total: PredicateValue
    is_not_explicit_target_claim_total: PredicateValue


# 【类卡｜数据模型｜建议重点阅读】PredicateExtractionResult
# 作用：第二步“谓词判断”的结构化输出，按案件保存谓词和金额关系。
class PredicateExtractionResult(BaseModel):
    """第二步“谓词判断”的结构化输出，按案件保存谓词和金额关系。"""

    cases: list[CasePredicateSet]
    amount_relations: list[AmountRelation]


# 【类卡｜数据模型｜认识即可】NormalizedRole
# 作用：经正反谓词核验后，供规则引擎使用的最终角色状态。
class NormalizedRole(str, Enum):
    """经正反谓词核验后，供规则引擎使用的最终角色状态。"""

    BOTH = "both"
    PASSIVE = "passive"
    ACTIVE = "active"
    OTHER = "other"
    UNKNOWN = "unknown"


# 【类卡｜数据模型｜认识即可】AmountStatus
# 作用：金额归一化的确定性状态。
class AmountStatus(str, Enum):
    """金额归一化的确定性状态。

    区间、上下界会交给 Z3 判断是否跨越门槛；约数、纯外币和无法解析金额
    则不能自动比较。
    """

    EXACT = "exact"
    RANGE = "range"
    LOWER_BOUND = "lower_bound"
    UPPER_BOUND = "upper_bound"
    APPROXIMATE = "approximate"
    FOREIGN = "foreign"
    INVALID = "invalid"
    MISSING = "missing"


# 【类卡｜数据模型｜认识即可】NormalizedAmountTrace
# 作用：一笔合格的“主体本人明确诉请总额”被程序解析后的调试记录。
class NormalizedAmountTrace(BaseModel):
    """一笔合格的“主体本人明确诉请总额”被程序解析后的调试记录。"""

    amount_id: str
    original_text: str
    status: AmountStatus
    minimum_yuan: str | None
    maximum_yuan: str | None
    explanation: str


# 【类卡｜数据模型｜认识即可】CaseLogicTrace
# 作用：单个案件的规则核验轨迹。
class CaseLogicTrace(BaseModel):
    """单个案件的规则核验轨迹。

    包含归纳角色、经证据支持的具体角色词、命中规则、Z3 已知事实、使用过的
    金额和未解决问题，供人工复核；它不会出现在业务方最终只含四字段的结果中。
    """

    case_id: str
    role: NormalizedRole
    verified_role_text: str | None = None
    level: ImportanceValue
    rule_id: str
    explanation: str
    z3_facts: list[str]
    amounts: list[NormalizedAmountTrace]
    missing_or_conflicting_facts: list[str]


# 【类卡｜数据模型｜建议重点阅读】PipelineTrace
# 作用：整篇文章的完整教学调试轨迹。
class PipelineTrace(BaseModel):
    """整篇文章的完整教学调试轨迹。

    ``technical_error`` 专门记录接口、超时或结构解析问题，避免这些技术失败
    被误写成业务结论。
    """

    model: str
    confidence_threshold: float
    terms: TermExtractionResult | None
    predicates: PredicateExtractionResult | None
    evidence_issues: list[str]
    case_results: list[CaseLogicTrace]
    technical_error: str | None


# 【类卡｜数据模型｜建议重点阅读】PipelineResult
# 作用：流水线内部返回值：公开结果加上仅供调试的轨迹。
class PipelineResult(BaseModel):
    """流水线内部返回值：公开结果加上仅供调试的轨迹。"""

    final: FinalOutput
    trace: PipelineTrace


# =============================================================================
# 第2部分：两次大模型提示词和文章编号
#
# 阅读方法：先看类卡/函数卡，再看函数开头的详细说明；函数内部只关注关键转折。
# =============================================================================

import json
from hashlib import sha256


# 第一段系统提示词把“只能抽取原文、必须拆分多案”等边界一次性固定下来。
TERM_SYSTEM_PROMPT = """
你是司法诉讼文本的术语识别器。你只负责从原文抽取术语，不判断重要性等级。

硬性要求：
1. 只能使用标题和正文中逐字存在的内容，不得补充外部知识。
2. 输入“主体”是本次要判断的目标主体；不要把子公司、母公司或关联公司当成主体本人。
3. 原样返回输入给出的 article_id；每个独立案件使用 case_1、case_2……；正文中每一笔金额使用 amount_1、amount_2……。金额编号只用于逐字回查和建立关系，不表示该金额已属于输入主体或可用于门槛判断。
4. 一篇文章有多个案件时必须拆开，不能把不同案件的角色、案由或金额合并。
5. text 是最小必要原文片段，context_quote/evidence_quote 是能说明含义的完整原文片段。
6. source 只能是 title 或 body。
7. 找不到就返回空列表，不要猜测。
8. confidence 是你对“这段原文确实属于该术语”的把握，不是重要性概率。
""".strip()


# 第二段系统提示词只允许模型回答谓词，不允许它提前直接给重要性等级。
PREDICATE_SYSTEM_PROMPT = """
你是司法诉讼文本的谓词判断器。你只判断预定义谓词，不直接输出重要性等级。

角色词典：
- 被动角色：被告、被申请人、被执行人、原审被告。
- 主动角色：原告、申请人、申请执行人、原审原告。
- 其他明确角色：第三人、案外人。
- 歧义角色：只有“上诉人、被上诉人、再审申请人”等表述，且无法还原原审身份。

硬性要求：
1. 只判断输入主体本人是否为案件直接当事人，不把子公司或关联公司的角色算给主体。
2. 每个正反谓词都必须单独判断为 true、false 或 unknown。
3. true/false 必须给出标题或正文中的逐字证据；没有充分证据就用 unknown。
4. 同一案件中主体同时是主动和被动角色时，两者可以都为 true；后续规则会采用被动优先。
5. 每个案件都要判断 ``has_explicit_target_claim_total`` / ``no_explicit_target_claim_total_stated``：只在原文明确写出“输入主体本人提出的诉请总额、涉案金额或诉讼标的总额”时才为 true；本金、利息、违约金等分项不能当作总额。
6. 对每一笔金额建立金额关系。``amount_belongs_to_case`` 只判断它是否属于该案件；``is_explicit_target_claim_total`` 只在它既属于该案件、又被原文明确写成输入主体本人诉请总额时才为 true。判决金额、对方反诉金额、注册资本和本金/利息等分项均不得为 true。
7. 原文没有充分说明时用 unknown；不得把多个金额相加，也不得根据常识推断“分项之和”或“主体提出了该金额”。
8. 不要比较5000万、1000万或300万门槛，金额计算由程序完成。
9. 不得使用输入以外的公司类型、股东背景或汇率知识。
""".strip()


# 【函数卡｜提示词｜建议阅读】build_term_user_prompt
# 作用：构造第一步术语识别的用户消息。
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
        "请识别下面舆情中的目标主体指代、所有独立诉讼案件、金额、案由、阶段和角色原文。\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )


# 【函数卡｜提示词｜建议重点阅读】make_article_id
# 作用：根据正文、主体和事件标签生成文章级稳定短编号。
def make_article_id(news: NewsInput) -> str:
    """根据正文、主体和事件标签生成文章级稳定短编号。

    参数：一条 ``NewsInput``。
    返回：``article_`` 加 12 位 SHA-256 摘要。
    限制：这是区分文章的工程编号，不是司法案号，也不能用来判断案件是否相同。
    """

    # 使用不常见的分隔符防止字段简单拼接后出现歧义，例如 ["ab", "c"] 与 ["a", "bc"]。
    source = "\u241f".join((news.title, news.body, news.subject, news.event_label))
    return "article_" + sha256(source.encode("utf-8")).hexdigest()[:12]


# 【函数卡｜提示词｜建议阅读】build_predicate_user_prompt
# 作用：构造第二步谓词判断的用户消息。
def build_predicate_user_prompt(
    news: NewsInput,
    terms: TermExtractionResult,
) -> str:
    """构造第二步谓词判断的用户消息。

    参数：``news`` 为原始输入；``terms`` 为已经通过第一步证据过滤的术语。
    返回：同时包含原文输入和案件/金额编号表的提示词。
    依赖：Pydantic JSON 序列化。
    限制：若第一步术语为空，第二步仍会收到空列表；是否人工确认由流水线决定。
    """

    news_payload = news.model_dump(by_alias=True, mode="json")
    terms_payload = terms.model_dump(mode="json")
    return (
        "请根据原文和第一步术语结果，为每个案件判断全部预定义谓词，并建立金额与案件的关系。\n\n"
        "# 原始输入\n"
        + json.dumps(news_payload, ensure_ascii=False, indent=2)
        + "\n\n# 第一步术语结果\n"
        + json.dumps(terms_payload, ensure_ascii=False, indent=2)
    )


# =============================================================================
# 第3部分：大模型调用接口
#
# 阅读方法：先看类卡/函数卡，再看函数开头的详细说明；函数内部只关注关键转折。
# =============================================================================

from typing import Any, Callable, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


# 当前项目指定的第三方平台配置。命令行可改模型或地址，但不会静默切换服务商。
DEFAULT_API_BASE_URL = "https://ark.cn-beijing.volces.com/api/coding/v3"
DEFAULT_MODEL = "deepseek-v4-flash-ga-260731"
DEFAULT_TIMEOUT_SECONDS = 120.0
API_KEY_ENV = "LLM_TOKEN_API_KEY"

# HTTPPost 的存在只是为了让离线测试能替换网络发送动作；日常运行无需理解它。
HTTPPost = Callable[[str, dict[str, str], bytes, float], bytes]


# 【类卡｜模型调用｜认识即可】LLMProcessingError
# 作用：可安全展示给使用者的模型处理错误。
class LLMProcessingError(RuntimeError):
    """可安全展示给使用者的模型处理错误。

    参数：``stage`` 标明初始化、第一步或第二步；``message`` 是已脱敏的短错误。
    作用：让流水线把技术失败明确转换为人工确认，而不是把接口异常伪装成业务
    等级判断。
    """

    # 【函数卡｜模型调用｜辅助函数，可后读】__init__
    # 作用：组合失败阶段和已脱敏信息，生成统一异常文本。
    def __init__(self, stage: str, message: str) -> None:
        """组合失败阶段和已脱敏信息，生成统一异常文本。"""

        super().__init__(f"{stage}失败：{message}")
        self.stage = stage


# 【类卡｜模型调用｜认识即可】LLMBackend
# 作用：LLM 后端的最小接口约定，便于注入真实模型或测试替身。
class LLMBackend(Protocol):
    """LLM 后端的最小接口约定，便于注入真实模型或测试替身。

    实现者必须提供模型名、术语识别和谓词判断两个方法；流水线不依赖具体的
    第三方平台，也不依赖测试中的假对象如何实现。
    """

    model: str

    # 【函数卡｜模型调用｜建议重点阅读】extract_terms
    # 作用：根据一条新闻抽取主体、案件、金额等第一步术语结果。
    def extract_terms(self, news: NewsInput) -> TermExtractionResult:
        """根据一条新闻抽取主体、案件、金额等第一步术语结果。"""

        ...

    # 【函数卡｜模型调用｜建议重点阅读】classify_predicates
    # 作用：根据新闻和有效术语，逐案判断互补谓词及金额归属。
    def classify_predicates(
        self,
        news: NewsInput,
        terms: TermExtractionResult,
    ) -> PredicateExtractionResult:
        """根据新闻和有效术语，逐案判断互补谓词及金额归属。"""

        ...


# 【类卡｜模型调用｜建议重点阅读】LLMTokenBackend
# 作用：调用 LLM Token 平台的 Chat Completions 接口，并在本地校验 JSON。
class LLMTokenBackend:
    """调用 LLM Token 平台的 Chat Completions 接口，并在本地校验 JSON。

    参数：模型名、Base URL、超时秒数；密钥默认只从 ``LLM_TOKEN_API_KEY``
    环境变量读取。``http_post`` 仅供离线测试替换网络发送动作。
    输出：``TermExtractionResult`` 或 ``PredicateExtractionResult``。
    依赖：第三方 ``/chat/completions`` 接口和本机环境变量。
    限制：平台教程没有承诺服务端 Pydantic Structured Outputs，所以程序将 JSON
    Schema 放进提示词，并在本地再次解析。网络或格式失败均转人工确认。
    """

    # 【函数卡｜模型调用｜辅助函数，可后读】__init__
    # 作用：保存第三方接口配置，但不在这里读取密钥或调用网络。
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_base_url: str = DEFAULT_API_BASE_URL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        api_key: str | None = None,
        http_post: HTTPPost | None = None,
    ) -> None:
        """保存配置，使非司法标签仍可在未配置密钥时直接退出。"""

        self.model = model
        self.api_base_url = api_base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._api_key = api_key
        self._http_post = http_post or _post_json

    # 【函数卡｜模型调用｜建议重点阅读】extract_terms
    # 作用：调用第一步提示词，返回案件、金额和其他术语的结构化结果。
    def extract_terms(self, news: NewsInput) -> TermExtractionResult:
        """请求并本地校验第一步术语结果，再用程序生成的文章编号覆盖模型回传值。"""

        try:
            payload = self._request_json_object(
                system_prompt=TERM_SYSTEM_PROMPT,
                user_prompt=build_term_user_prompt(news),
                response_model=TermExtractionResult,
                stage="第一步术语识别",
            )
            result = TermExtractionResult.model_validate(payload)
        except LLMProcessingError:
            raise
        except ValidationError as exc:
            raise LLMProcessingError("第一步术语识别", "返回 JSON 不符合术语数据结构") from exc
        except Exception as exc:
            raise LLMProcessingError("第一步术语识别", _safe_error(exc)) from exc
        return result.model_copy(update={"article_id": make_article_id(news)})

    # 【函数卡｜模型调用｜建议重点阅读】classify_predicates
    # 作用：调用第二步提示词，逐案返回互补谓词和金额归属关系。
    def classify_predicates(
        self,
        news: NewsInput,
        terms: TermExtractionResult,
    ) -> PredicateExtractionResult:
        """请求并本地校验第二步谓词；原文证据的真假仍由后续模块复查。"""

        try:
            payload = self._request_json_object(
                system_prompt=PREDICATE_SYSTEM_PROMPT,
                user_prompt=build_predicate_user_prompt(news, terms),
                response_model=PredicateExtractionResult,
                stage="第二步谓词判断",
            )
            return PredicateExtractionResult.model_validate(payload)
        except LLMProcessingError:
            raise
        except ValidationError as exc:
            raise LLMProcessingError("第二步谓词判断", "返回 JSON 不符合谓词数据结构") from exc
        except Exception as exc:
            raise LLMProcessingError("第二步谓词判断", _safe_error(exc)) from exc

    # 【函数卡｜模型调用｜建议重点阅读】_request_json_object
    # 作用：把真实数据模型转换成 Schema，发送请求并取回 JSON 对象。
    def _request_json_object(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[BaseModel],
        stage: str,
    ) -> dict[str, Any]:
        """执行 Schema → 提示词 → HTTP → 模型文本 → JSON 的单次数据流。

        不发送原 OpenAI 专用 ``reasoning`` 参数，也不依赖未确认支持的服务端
        Structured Outputs；模型返回后必须交给本地 ``model_validate`` 核验。
        """

        # Pydantic 自动给出真实字段表，避免模型在复杂嵌套结构中漏字段或猜字段名。
        schema = response_model.model_json_schema()
        structured_system_prompt = (
            f"{system_prompt}\n\n"
            "# 严格输出格式\n"
            "只能返回一个合法 JSON 对象，不要 Markdown 代码块、解释性文字或等级结论。\n"
            "字段名、嵌套层级、枚举取值和必填项必须符合以下 JSON Schema：\n"
            + json.dumps(schema, ensure_ascii=False)
        )
        request_body = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": structured_system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            ensure_ascii=False,
        ).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._get_api_key()}",
            "Content-Type": "application/json",
        }
        try:
            raw_response = self._http_post(
                f"{self.api_base_url}/chat/completions",
                headers,
                request_body,
                self.timeout_seconds,
            )
        except LLMProcessingError:
            raise
        except Exception as exc:
            raise LLMProcessingError(stage, _safe_error(exc)) from exc
        return _parse_json_object(_extract_chat_content(raw_response, stage), stage)

    # 【函数卡｜模型调用｜辅助函数，可后读】_get_api_key
    # 作用：只在真正请求前读取本机密钥，绝不写入输入、日志或最终结果。
    def _get_api_key(self) -> str:
        """返回密钥；正常运行只读环境变量，未配置则给出不含密钥的错误。"""

        api_key = self._api_key or os.getenv(API_KEY_ENV, "")
        if not api_key.strip():
            raise LLMProcessingError("模型初始化", f"未配置环境变量 {API_KEY_ENV}")
        return api_key.strip()


# 【函数卡｜模型调用｜辅助函数，可后读】_post_json
# 作用：用 Python 标准库向第三方接口发送一段 JSON。
def _post_json(url: str, headers: dict[str, str], body: bytes, timeout: float) -> bytes:
    """发送 HTTP POST，并只保留简短错误，不公开服务端响应正文。"""

    request = Request(url, data=body, headers=headers, method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.read()
    except HTTPError as exc:
        raise RuntimeError(f"第三方接口返回 HTTP {exc.code} {exc.reason}") from exc
    except URLError as exc:
        raise RuntimeError("无法连接第三方接口，请检查网络、Base URL 或本机网络权限") from exc


# 【函数卡｜模型调用｜辅助函数，可后读】_extract_chat_content
# 作用：从标准 Chat Completions 响应中取 ``choices[0].message.content``。
def _extract_chat_content(raw_response: bytes, stage: str) -> str:
    """只接受第一条候选答案的非空文本，避免把未知接口格式当成事实。"""

    try:
        response = json.loads(raw_response.decode("utf-8"))
        content = response["choices"][0]["message"]["content"]
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
        raise LLMProcessingError(stage, "第三方接口响应不含标准 Chat Completions 文本") from exc
    if not isinstance(content, str) or not content.strip():
        raise LLMProcessingError(stage, "第三方接口返回了空的或非文本模型内容")
    return content


# 【函数卡｜模型调用｜辅助函数，可后读】_parse_json_object
# 作用：解析模型的 JSON 对象；只容忍首尾 Markdown 围栏，不从解释文字中猜事实。
def _parse_json_object(content: str, stage: str) -> dict[str, Any]:
    """把模型文本变成字典；无效 JSON、数组或截断回复一律作为技术失败。"""

    cleaned = content.strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2:
            cleaned = "\n".join(lines[1:-1]).strip()
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMProcessingError(stage, "模型未返回可解析的 JSON 对象") from exc
    if not isinstance(value, dict):
        raise LLMProcessingError(stage, "模型返回的 JSON 顶层不是对象")
    return value


# 【函数卡｜模型调用｜辅助函数，可后读】_safe_error
# 作用：把异常压缩为可展示文本，避免泄露密钥、原文或过长调试信息。
def _safe_error(exc: Exception) -> str:
    """把异常压缩为可展示文本，避免泄露密钥、原文或过长调试信息。"""

    name = type(exc).__name__
    message = str(exc).replace("\n", " ").strip()
    if len(message) > 240:
        message = message[:237] + "..."
    return f"{name}: {message}" if message else name


# =============================================================================
# 第4部分：原文证据和置信度安全检查
#
# 阅读方法：先看类卡/函数卡，再看函数开头的详细说明；函数内部只关注关键转折。
# =============================================================================

from dataclasses import dataclass


# 【类卡｜证据校验｜认识即可】ArticleText
# 作用：把标题和正文封装为可按来源查找证据的文章对象。
@dataclass(frozen=True)
class ArticleText:
    """把标题和正文封装为可按来源查找证据的文章对象。

    依赖：``EvidenceSource``。
    限制：使用的是严格子串匹配；证据中的空格会去除首尾，但不会做同义词、
    繁简转换或模糊匹配，目的是保证人工可原样回查。
    """

    title: str
    body: str

    # 【函数卡｜证据校验｜辅助函数，可后读】source_text
    # 作用：按 ``title`` 或 ``body`` 取回对应原文。
    def source_text(self, source: EvidenceSource) -> str:
        """按 ``title`` 或 ``body`` 取回对应原文。"""

        return self.title if source == EvidenceSource.TITLE else self.body

    # 【函数卡｜证据校验｜辅助函数，可后读】contains
    # 作用：判断一段证据是否逐字出现在指定来源；空证据直接视为不成立。
    def contains(self, quote: str | None, source: EvidenceSource | None) -> bool:
        """判断一段证据是否逐字出现在指定来源；空证据直接视为不成立。"""

        if not quote or source is None:
            return False
        return quote.strip() in self.source_text(source)


# 【函数卡｜证据校验｜辅助函数，可后读】_valid_term_evidence
# 作用：同时验证术语短片段和上下文证据均能在同一来源中找到。
def _valid_term_evidence(
    article: ArticleText,
    text: str,
    quote: str,
    source: EvidenceSource,
) -> bool:
    """同时验证术语短片段和上下文证据均能在同一来源中找到。"""

    source_text = article.source_text(source)
    return bool(text.strip()) and text.strip() in source_text and quote.strip() in source_text


# 【函数卡｜证据校验｜建议重点阅读】sanitize_terms
# 作用：过滤第一步术语结果中不可靠的记录。
def sanitize_terms(
    result: TermExtractionResult,
    article: ArticleText,
    confidence_threshold: float,
) -> tuple[TermExtractionResult, list[str]]:
    """过滤第一步术语结果中不可靠的记录。

    参数：``result`` 为模型返回；``article`` 为原文；``confidence_threshold`` 为
    最低置信度。
    返回：只保留有效记录的新术语结果，以及被过滤原因列表。
    数据流：主体/案件/金额/其他术语各自独立过滤，避免一种术语的问题影响另
    一类术语。
    """

    issues: list[str] = []

    # 主体指代是后续判断“主体本人是否直接涉诉”的前提，先单独过滤。
    subject_mentions = []
    for item in result.subject_mentions:
        if item.confidence < confidence_threshold:
            issues.append(f"{item.mention_id}: 术语置信度低于{confidence_threshold}")
            continue
        if not _valid_term_evidence(article, item.text, item.context_quote, item.source):
            issues.append(f"{item.mention_id}: 主体术语证据不能在原文逐字找到")
            continue
        subject_mentions.append(item)

    # 案件无有效证据时不能创建 case_id，避免后续金额和角色归属到虚构案件。
    cases = []
    for item in result.cases:
        if item.confidence < confidence_threshold:
            issues.append(f"{item.case_id}: 案件术语置信度低于{confidence_threshold}")
            continue
        if not _valid_term_evidence(article, item.text, item.evidence_quote, item.source):
            issues.append(f"{item.case_id}: 案件证据不能在原文逐字找到")
            continue
        cases.append(item)

    # 这里仅验证金额原文存在；金额是否为诉请、是否属于某案由第二步决定。
    amounts = []
    for item in result.amounts:
        if item.confidence < confidence_threshold:
            issues.append(f"{item.amount_id}: 金额术语置信度低于{confidence_threshold}")
            continue
        if not _valid_term_evidence(article, item.text, item.context_quote, item.source):
            issues.append(f"{item.amount_id}: 金额证据不能在原文逐字找到")
            continue
        amounts.append(item)

    # 案由、阶段、角色等辅助术语主要用于解释和摘要，同样必须可回查。
    other_terms = []
    for item in result.other_terms:
        if item.confidence < confidence_threshold:
            issues.append(f"{item.mention_id}: 其他术语置信度低于{confidence_threshold}")
            continue
        if not _valid_term_evidence(article, item.text, item.context_quote, item.source):
            issues.append(f"{item.mention_id}: 其他术语证据不能在原文逐字找到")
            continue
        other_terms.append(item)

    return (
        TermExtractionResult(
            article_id=result.article_id,
            subject_mentions=subject_mentions,
            cases=cases,
            amounts=amounts,
            other_terms=other_terms,
        ),
        issues,
    )


# 【函数卡｜证据校验｜辅助函数，可后读】_sanitize_value
# 作用：把单个谓词的低置信度或无证据已知结论降级为 unknown。
def _sanitize_value(
    value: PredicateValue,
    article: ArticleText,
    confidence_threshold: float,
    label: str,
    issues: list[str],
) -> PredicateValue:
    """把单个谓词的低置信度或无证据已知结论降级为 unknown。

    限制：unknown 保持 unknown，不会因缺少证据被改写为 false；这是开放世界
    规则的关键，避免“原文未说”被误解为“明确否定”。
    """

    if value.value == TruthValue.UNKNOWN:
        return value
    if value.confidence < confidence_threshold:
        issues.append(f"{label}: 谓词置信度低于{confidence_threshold}，改为unknown")
        return value.model_copy(update={"value": TruthValue.UNKNOWN})
    if not article.contains(value.evidence_quote, value.source):
        issues.append(f"{label}: 谓词证据不能在原文逐字找到，改为unknown")
        return value.model_copy(update={"value": TruthValue.UNKNOWN})
    return value


# 【函数卡｜证据校验｜辅助函数，可后读】_sanitize_pair
# 作用：校验一对互补谓词，并处理正反两边同时为真的冲突。
def _sanitize_pair(
    positive: PredicateValue,
    negative: PredicateValue,
    article: ArticleText,
    confidence_threshold: float,
    label: str,
    issues: list[str],
) -> tuple[PredicateValue, PredicateValue]:
    """校验一对互补谓词，并处理正反两边同时为真的冲突。

    返回：可能被降级后的正、反谓词。
    数据规则：两边同时 true 或同时 false 都代表互补关系不一致，因此两边均
    改为 unknown，交由后续人工确认。
    """

    positive = _sanitize_value(
        positive,
        article,
        confidence_threshold,
        f"{label}.positive",
        issues,
    )
    negative = _sanitize_value(
        negative,
        article,
        confidence_threshold,
        f"{label}.negative",
        issues,
    )

    if positive.value == TruthValue.TRUE and negative.value == TruthValue.TRUE:
        issues.append(f"{label}: 正反谓词同时为true，均改为unknown")
        return (
            positive.model_copy(update={"value": TruthValue.UNKNOWN}),
            negative.model_copy(update={"value": TruthValue.UNKNOWN}),
        )
    if positive.value == TruthValue.FALSE and negative.value == TruthValue.FALSE:
        issues.append(f"{label}: 正反谓词同时为false，均改为unknown")
        return (
            positive.model_copy(update={"value": TruthValue.UNKNOWN}),
            negative.model_copy(update={"value": TruthValue.UNKNOWN}),
        )
    return positive, negative


# 【函数卡｜证据校验｜建议重点阅读】sanitize_predicates
# 作用：过滤第二步谓词和金额关系，确保它们只引用有效术语。
def sanitize_predicates(
    result: PredicateExtractionResult,
    terms: TermExtractionResult,
    article: ArticleText,
    confidence_threshold: float,
) -> tuple[PredicateExtractionResult, list[str]]:
    """过滤第二步谓词和金额关系，确保它们只引用有效术语。

    参数：模型谓词结果、已过滤术语、原文、置信度阈值。
    返回：可交给金额和规则模块的谓词结果，以及全部问题说明。
    限制：引用不存在案件或金额编号的记录会被直接丢弃；这防止模型凭空新增
    案件、金额或跨案件关联。
    """

    issues: list[str] = []
    # 第二步只能使用第一步保留下来的编号，形成“术语 → 谓词”的受控数据流。
    valid_case_ids = {item.case_id for item in terms.cases}
    valid_amount_ids = {item.amount_id for item in terms.amounts}

    # 逐案清洗四组核心互补谓词：直接当事人、被动、主动、是否存在主体本人
    # 的明确诉请总额。最后一组不能用本金、利息等分项证据代替。
    cases = []
    for item in result.cases:
        if item.case_id not in valid_case_ids:
            issues.append(f"{item.case_id}: 谓词引用了不存在或无效的案件")
            continue

        direct, not_direct = _sanitize_pair(
            item.is_direct_party,
            item.is_not_direct_party,
            article,
            confidence_threshold,
            f"{item.case_id}.direct_party",
            issues,
        )
        passive, not_passive = _sanitize_pair(
            item.is_passive_party,
            item.is_not_passive_party,
            article,
            confidence_threshold,
            f"{item.case_id}.passive_party",
            issues,
        )
        active, not_active = _sanitize_pair(
            item.is_active_party,
            item.is_not_active_party,
            article,
            confidence_threshold,
            f"{item.case_id}.active_party",
            issues,
        )
        has_total, no_total = _sanitize_pair(
            item.has_explicit_target_claim_total,
            item.no_explicit_target_claim_total_stated,
            article,
            confidence_threshold,
            f"{item.case_id}.explicit_target_claim_total",
            issues,
        )
        cases.append(
            item.model_copy(
                update={
                    "is_direct_party": direct,
                    "is_not_direct_party": not_direct,
                    "is_passive_party": passive,
                    "is_not_passive_party": not_passive,
                    "is_active_party": active,
                    "is_not_active_party": not_active,
                    "has_explicit_target_claim_total": has_total,
                    "no_explicit_target_claim_total_stated": no_total,
                }
            )
        )

    # 金额关系需要同时引用有效案件和有效金额，任一编号失效都不能进入金额计算。
    relations: list[AmountRelation] = []
    for item in result.amount_relations:
        if item.case_id not in valid_case_ids or item.amount_id not in valid_amount_ids:
            issues.append(
                f"{item.case_id}/{item.amount_id}: 金额关系引用了不存在或无效的术语"
            )
            continue
        belongs, not_belongs = _sanitize_pair(
            item.amount_belongs_to_case,
            item.amount_does_not_belong_to_case,
            article,
            confidence_threshold,
            f"{item.case_id}.{item.amount_id}.belongs",
            issues,
        )
        target_total, not_target_total = _sanitize_pair(
            item.is_explicit_target_claim_total,
            item.is_not_explicit_target_claim_total,
            article,
            confidence_threshold,
            f"{item.case_id}.{item.amount_id}.explicit_target_claim_total",
            issues,
        )
        relations.append(
            item.model_copy(
                update={
                    "amount_belongs_to_case": belongs,
                    "amount_does_not_belong_to_case": not_belongs,
                    "is_explicit_target_claim_total": target_total,
                    "is_not_explicit_target_claim_total": not_target_total,
                }
            )
        )

    return PredicateExtractionResult(cases=cases, amount_relations=relations), issues


# =============================================================================
# 第5部分：金额识别、换算与主体本人明确总额核验
#
# 阅读方法：先看类卡/函数卡，再看函数开头的详细说明；函数内部只关注关键转折。
# =============================================================================

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation


# 先识别外币：即使数字后带“元”，美元、港元等也不能默认按人民币比较。
_FOREIGN_CURRENCIES = re.compile(
    r"美元|港元|欧元|日元|英镑|澳元|加元|新加坡元|韩元|卢布"
)
# 金额正则同时支持阿拉伯数字（如 5,000.5）和常见中文数字（如 三百）。
_NUMBER = r"[0-9][0-9,]*(?:\.[0-9]+)?|[零〇一二两三四五六七八九十百千万亿点]+"
_UNIT = r"亿元|万元|亿|万|元"


# 【类卡｜金额处理｜建议重点阅读】AmountInterval
# 作用：可用于规则判断的人民币金额范围。
@dataclass(frozen=True)
class AmountInterval:
    """可用于规则判断的人民币金额范围。

    ``minimum_yuan`` 和 ``maximum_yuan`` 可以任一为空，分别表示只有上界或
    下界。区间跨越门槛时，Z3 无法唯一证明等级，会转人工确认。
    """

    minimum_yuan: Decimal | None
    maximum_yuan: Decimal | None
    status: AmountStatus


# 【类卡｜金额处理｜建议重点阅读】CaseAmountResult
# 作用：一个案件的最终可用金额、每笔解析轨迹和未解决问题。
@dataclass(frozen=True)
class CaseAmountResult:
    """一个案件的最终可用金额、每笔解析轨迹和未解决问题。"""

    interval: AmountInterval | None
    traces: list[NormalizedAmountTrace]
    issues: list[str]


# 【函数卡｜金额处理｜建议重点阅读】parse_amount_text
# 作用：把一段金额原文解析为人民币精确值、区间或上下界。
def parse_amount_text(text: str) -> AmountInterval | None:
    """把一段金额原文解析为人民币精确值、区间或上下界。

    参数：``text`` 是第一步模型抽取且已通过原文回查的金额片段。
    返回：``AmountInterval``；理论上当前实现总会返回对象，保留 ``None`` 类型
    是为了兼容未来解析器扩展。
    依赖：正则、``Decimal`` 和中文数字转换函数。
    限制：不查外部汇率；纯外币、约数、单位不明或错误区间不会被自动定级。
    """

    # NFKC 把全角数字、全角标点等转换为统一形式，减少同一金额的写法差异。
    normalized = unicodedata.normalize("NFKC", text).replace(" ", "")

    # 外币和人民币等值金额同时出现时，只使用原文明确写出的人民币等值金额。
    if _FOREIGN_CURRENCIES.search(normalized):
        rmb_match = re.search(
            rf"(?:折合|约合)?人民币(?:约)?(?P<number>{_NUMBER})(?P<unit>{_UNIT})",
            normalized,
        )
        if rmb_match is None:
            rmb_match = re.search(
                rf"(?:折合|约合)?(?:约)?(?P<number>{_NUMBER})(?P<unit>亿元|万元|元)人民币",
                normalized,
            )
        if rmb_match is None:
            return AmountInterval(None, None, AmountStatus.FOREIGN)
        value = _to_yuan(rmb_match.group("number"), rmb_match.group("unit"))
        if value is None:
            return AmountInterval(None, None, AmountStatus.INVALID)
        if "约" in rmb_match.group(0):
            return AmountInterval(None, None, AmountStatus.APPROXIMATE)
        return AmountInterval(value, value, AmountStatus.EXACT)

    # 例如“500万至1000万元”：两端单位可以不同，缺失的一端沿用另一端单位。
    range_match = re.search(
        rf"(?P<n1>{_NUMBER})(?P<u1>{_UNIT})?(?:至|到|[-—~～])"
        rf"(?P<n2>{_NUMBER})(?P<u2>{_UNIT})",
        normalized,
    )
    if range_match:
        unit1 = range_match.group("u1") or range_match.group("u2")
        low = _to_yuan(range_match.group("n1"), unit1)
        high = _to_yuan(range_match.group("n2"), range_match.group("u2"))
        if low is None or high is None or low > high:
            return AmountInterval(None, None, AmountStatus.INVALID)
        return AmountInterval(low, high, AmountStatus.RANGE)

    # 非区间时，先找“数字 + 单位”的基础金额，再结合前后词判断上下界或约数。
    match = re.search(rf"(?P<number>{_NUMBER})(?P<unit>{_UNIT})", normalized)
    if match is None:
        return AmountInterval(None, None, AmountStatus.INVALID)
    value = _to_yuan(match.group("number"), match.group("unit"))
    if value is None:
        return AmountInterval(None, None, AmountStatus.INVALID)

    prefix = normalized[: match.start()]
    suffix = normalized[match.end() :]
    # “超过/低于”是严格不等式，金额按分保存，因此用 0.01 元表达最小差额。
    if re.search(r"超过|超出|大于|逾", prefix + suffix):
        return AmountInterval(value + Decimal("0.01"), None, AmountStatus.LOWER_BOUND)
    if re.search(r"至少|不低于|不少于", prefix + suffix):
        return AmountInterval(value, None, AmountStatus.LOWER_BOUND)
    if re.search(r"以上", suffix):
        return AmountInterval(value, None, AmountStatus.LOWER_BOUND)
    if re.search(r"少于|低于|小于", prefix + suffix):
        maximum = max(Decimal("0"), value - Decimal("0.01"))
        return AmountInterval(None, maximum, AmountStatus.UPPER_BOUND)
    if re.search(r"至多|不高于|不超过", prefix + suffix):
        return AmountInterval(None, value, AmountStatus.UPPER_BOUND)
    if re.search(r"以下", suffix):
        return AmountInterval(None, value, AmountStatus.UPPER_BOUND)
    if re.search(r"约|大约|近|左右", prefix + suffix):
        return AmountInterval(None, None, AmountStatus.APPROXIMATE)
    return AmountInterval(value, value, AmountStatus.EXACT)


# 【函数卡｜金额处理｜建议重点阅读】normalize_case_amount
# 作用：取得一个案件可用于门槛判断的唯一明确诉请总额。
def normalize_case_amount(
    case_id: str,
    amounts: list[AmountMention],
    relations: list[AmountRelation],
) -> CaseAmountResult:
    """取得一个案件可用于门槛判断的唯一明确诉请总额。

    参数：``case_id`` 指定当前案件；``amounts`` 是有效金额术语；``relations``
    是金额与案件的有效谓词关系。
    返回：案件金额范围、每笔解析记录和冲突/缺失原因。
    规则：只接受正文明确写出的、属于输入主体本人且属于当前案件的诉请总额；
    本金、利息、违约金等分项一律不相加。不同案件绝不相加；多个明确总额冲突、
    约数和无人民币等值外币均转人工确认。
    """

    # 先按 amount_id 建索引；关系表只保存编号，原文金额在该索引中取回。
    amount_by_id = {item.amount_id: item for item in amounts}
    traces: list[NormalizedAmountTrace] = []
    issues: list[str] = []
    usable: list[tuple[AmountMention, AmountInterval]] = []

    # 一笔金额必须同时满足案件归属和“主体本人明确诉请总额”两个已核验证词。
    # 金额编号在这里把第二步关系精确连回第一步的原文金额片段。
    for relation in relations:
        if relation.case_id != case_id or not _relation_is_true(relation):
            continue
        mention = amount_by_id.get(relation.amount_id)
        if mention is None:
            issues.append(f"{relation.amount_id}: 找不到对应金额术语")
            continue
        interval = parse_amount_text(mention.text)
        if interval is None:
            interval = AmountInterval(None, None, AmountStatus.INVALID)
        trace = _make_trace(mention, interval)
        traces.append(trace)
        if interval.status in {
            AmountStatus.FOREIGN,
            AmountStatus.INVALID,
            AmountStatus.APPROXIMATE,
        }:
            issues.append(f"{mention.amount_id}: {trace.explanation}")
            continue
        usable.append((mention, interval))

    # 同一金额可能被模型重复关联，先按 amount_id 去重，避免重复输出被误判为冲突。
    unique_totals = {mention.amount_id: interval for mention, interval in usable}
    if not unique_totals:
        if not issues:
            issues.append("没有正文明确写出的、属于输入主体本人诉请的案件总金额")
        return CaseAmountResult(None, traces, issues)

    # 同一案件只允许一个可用总额；多个不同总额意味着正文或关系判断存在冲突，
    # 不能由程序任选其中一个作为门槛依据。
    distinct = {
        (interval.minimum_yuan, interval.maximum_yuan, interval.status)
        for interval in unique_totals.values()
    }
    if len(distinct) > 1:
        issues.append("同一案件出现相互冲突的主体本人明确诉请总额")
        return CaseAmountResult(None, traces, issues)
    return CaseAmountResult(next(iter(unique_totals.values())), traces, issues)


# 【函数卡｜金额处理｜辅助函数，可后读】_relation_is_true
# 作用：判断金额是否可作为主体本人在当前案件的明确诉请总额。
def _relation_is_true(relation: AmountRelation) -> bool:
    """判断金额是否可作为主体本人在当前案件的明确诉请总额。

    两组正向谓词都必须为 true，且各自反向谓词不能为 true：既要证明金额属于
    当前案件，也要证明正文明确把它写成输入主体本人的诉请总额。任一信息未知、
    为假或冲突时都不使用。
    """

    belongs = relation.amount_belongs_to_case.value
    not_belongs = relation.amount_does_not_belong_to_case.value
    target_total = relation.is_explicit_target_claim_total.value
    not_target_total = relation.is_not_explicit_target_claim_total.value
    return (
        belongs == TruthValue.TRUE
        and not_belongs != TruthValue.TRUE
        and target_total == TruthValue.TRUE
        and not_target_total != TruthValue.TRUE
    )


# 【函数卡｜金额处理｜辅助函数，可后读】_make_trace
# 作用：把内部金额范围转换成可写入调试 JSON 的文字记录。
def _make_trace(
    mention: AmountMention,
    interval: AmountInterval,
) -> NormalizedAmountTrace:
    """把内部金额范围转换成可写入调试 JSON 的文字记录。"""

    explanations = {
        AmountStatus.EXACT: "已换算为确定的人民币金额",
        AmountStatus.RANGE: "金额是区间，将核验整个区间是否跨越门槛",
        AmountStatus.LOWER_BOUND: "金额只有下界，将核验是否足以确定等级",
        AmountStatus.UPPER_BOUND: "金额只有上界，将核验是否足以确定等级",
        AmountStatus.APPROXIMATE: "金额带有约数表达，不能自动进行精确门槛判断",
        AmountStatus.FOREIGN: "只有外币金额，原文没有人民币等值金额",
        AmountStatus.INVALID: "程序无法可靠解析该金额",
        AmountStatus.MISSING: "没有金额",
    }
    return NormalizedAmountTrace(
        amount_id=mention.amount_id,
        original_text=mention.text,
        status=interval.status,
        minimum_yuan=_decimal_text(interval.minimum_yuan),
        maximum_yuan=_decimal_text(interval.maximum_yuan),
        explanation=explanations[interval.status],
    )


# 【函数卡｜金额处理｜辅助函数，可后读】_to_yuan
# 作用：把阿拉伯或中文数字乘以元、万、亿单位，统一为人民币元。
def _to_yuan(number_text: str, unit: str) -> Decimal | None:
    """把阿拉伯或中文数字乘以元、万、亿单位，统一为人民币元。

    限制：只解析金额词本身，不验证币种、案件归属或是否为诉请；这些职责分别
    由 ``parse_amount_text`` 和 ``normalize_case_amount`` 承担。
    """

    try:
        if re.fullmatch(r"[0-9][0-9,]*(?:\.[0-9]+)?", number_text):
            number = Decimal(number_text.replace(",", ""))
        else:
            number = _chinese_to_decimal(number_text)
        multipliers = {
            "元": Decimal("1"),
            "万": Decimal("10000"),
            "万元": Decimal("10000"),
            "亿": Decimal("100000000"),
            "亿元": Decimal("100000000"),
        }
        return number * multipliers[unit]
    except (InvalidOperation, KeyError, ValueError):
        return None


# 【函数卡｜金额处理｜辅助函数，可后读】_chinese_to_decimal
# 作用：把中文数字（含“小数点”）转为 ``Decimal``，避免浮点精度误差。
def _chinese_to_decimal(text: str) -> Decimal:
    """把中文数字（含“小数点”）转为 ``Decimal``，避免浮点精度误差。"""

    digits = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    if "点" in text:
        integer_text, fractional_text = text.split("点", 1)
        integer = _chinese_integer(integer_text, digits) if integer_text else 0
        fractional = "".join(str(digits[char]) for char in fractional_text)
        return Decimal(f"{integer}.{fractional}")
    return Decimal(_chinese_integer(text, digits))


# 【函数卡｜金额处理｜辅助函数，可后读】_chinese_integer
# 作用：解析中文整数的十、百、千、万、亿层级。
def _chinese_integer(text: str, digits: dict[str, int]) -> int:
    """解析中文整数的十、百、千、万、亿层级。

    例如“三百二十万”会先在万以内累积 320，再乘以 10000。该函数不处理
    非金额中文文本，遇到未知字符会抛出 ``ValueError`` 交给上层安全降级。
    """

    if all(char in digits for char in text):
        return int("".join(str(digits[char]) for char in text))
    unit_values = {"十": 10, "百": 100, "千": 1000, "万": 10000, "亿": 100000000}
    total = 0
    section = 0
    number = 0
    # number 保存最近读到的个位数；section 保存万以内的小节；total 保存更高位。
    for char in text:
        if char in digits:
            number = digits[char]
            continue
        unit = unit_values.get(char)
        if unit is None:
            raise ValueError("无法识别的中文数字")
        if unit < 10000:
            section += (number or 1) * unit
        else:
            section += number
            total = (total + section) * unit
            section = 0
        number = 0
    return total + section + number


# 【函数卡｜金额处理｜辅助函数，可后读】_decimal_text
# 作用：把 ``Decimal`` 安全序列化为 JSON 友好的普通字符串。
def _decimal_text(value: Decimal | None) -> str | None:
    """把 ``Decimal`` 安全序列化为 JSON 友好的普通字符串。"""

    if value is None:
        return None
    return format(value.normalize(), "f")


# =============================================================================
# 第6部分：Z3业务规则和等级证明
#
# 阅读方法：先看类卡/函数卡，再看函数开头的详细说明；函数内部只关注关键转折。
# =============================================================================

from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP

from z3 import And, Bool, BoolVal, Int, Not, Or, Solver, unsat


# 门槛统一使用“人民币元”；写成 Decimal 是为了避免 0.1 一类浮点误差。
FINANCIAL_THRESHOLD = Decimal("50000000")
STATE_INDUSTRIAL_THRESHOLD = Decimal("10000000")
PRIVATE_INDUSTRIAL_THRESHOLD = Decimal("3000000")


# 【类卡｜业务规则｜建议重点阅读】CaseFacts
# 作用：送入 Z3 前一个案件的已核验业务事实。
@dataclass(frozen=True)
class CaseFacts:
    """送入 Z3 前一个案件的已核验业务事实。

    ``missing_or_conflicting_facts`` 不直接作为 Z3 公式的一部分，但会在无法
    唯一证明等级时回传给人工复核。
    """

    case_id: str
    role: NormalizedRole
    subject_type: SubjectType | None
    shareholder_background: ShareholderBackground | None
    amount: AmountInterval | None
    missing_or_conflicting_facts: list[str] = field(default_factory=list)


# 【类卡｜业务规则｜建议重点阅读】LogicDecision
# 作用：Z3 对一个案件给出的等级、命中规则及可解释事实。
@dataclass(frozen=True)
class LogicDecision:
    """Z3 对一个案件给出的等级、命中规则及可解释事实。"""

    level: ImportanceValue
    rule_id: str
    explanation: str
    z3_facts: list[str]
    missing_or_conflicting_facts: list[str]


# 【函数卡｜业务规则｜建议重点阅读】evaluate_case
# 作用：证明单个案件应为等级 3、等级 2，还是需人工确认。
def evaluate_case(facts: CaseFacts) -> LogicDecision:
    """证明单个案件应为等级 3、等级 2，还是需人工确认。

    参数：``facts`` 是已从原文证据、谓词和金额模块汇总的案件事实。
    返回：``LogicDecision``，其中 ``z3_facts`` 可用于检查求解器实际使用了什么。
    依赖：Z3 SMT Solver。
    核心规则：被动角色直接命中 R3-1；主动角色需同时满足主体属性、完整金额和
    对应门槛；完整但未命中 R3 才能证明 R2-1。
    限制：金额区间跨门槛或主体属性缺失时，公式不会唯一成立，必须人工确认。
    """

    # 为当前 case_id 创建独立逻辑变量，确保多案件之间绝不会共享角色或金额事实。
    solver = Solver()
    direct = Bool(f"{facts.case_id}_direct")
    passive = Bool(f"{facts.case_id}_passive")
    active = Bool(f"{facts.case_id}_active")
    other = Bool(f"{facts.case_id}_other")
    financial = Bool(f"{facts.case_id}_financial")
    industrial = Bool(f"{facts.case_id}_industrial")
    state_owned = Bool(f"{facts.case_id}_state_owned")
    private_owned = Bool(f"{facts.case_id}_private_owned")
    amount_known = Bool(f"{facts.case_id}_amount_known")
    amount_fen = Int(f"{facts.case_id}_amount_fen")
    complete = Bool(f"{facts.case_id}_facts_complete")
    level3 = Bool(f"{facts.case_id}_level3")
    level2 = Bool(f"{facts.case_id}_level2")

    # 基础一致性约束：金额不能为负；主体类型和股东背景在同一维度不能同时为两类。
    solver.add(amount_fen >= 0)
    solver.add(Or(financial, industrial), Not(And(financial, industrial)))
    solver.add(Or(state_owned, private_owned), Not(And(state_owned, private_owned)))

    # 同时写入机器可计算约束和人可阅读的 z3_facts，便于调试时核对二者一致。
    z3_facts: list[str] = []
    _bind_role(solver, facts.role, direct, passive, active, other, z3_facts)
    _bind_subject_type(solver, facts.subject_type, financial, industrial, z3_facts)
    _bind_ownership(
        solver,
        facts.shareholder_background,
        state_owned,
        private_owned,
        z3_facts,
    )

    # 金额已知时把区间写成 >= / <= 约束；未知时明确写 amount_known=false。
    if facts.amount is None:
        solver.add(amount_known == BoolVal(False))
        z3_facts.append("amount_known = false")
    else:
        solver.add(amount_known == BoolVal(True))
        z3_facts.append("amount_known = true")
        if facts.amount.minimum_yuan is not None:
            minimum_fen = _yuan_to_fen(facts.amount.minimum_yuan)
            solver.add(amount_fen >= minimum_fen)
            z3_facts.append(f"amount >= {facts.amount.minimum_yuan}元")
        if facts.amount.maximum_yuan is not None:
            maximum_fen = _yuan_to_fen(facts.amount.maximum_yuan)
            solver.add(amount_fen <= maximum_fen)
            z3_facts.append(f"amount <= {facts.amount.maximum_yuan}元")

    # “事实完整”是主动角色规则的硬门槛，不能因金额很大就绕过缺失主体属性。
    facts_complete = _facts_are_complete(facts)
    solver.add(complete == BoolVal(facts_complete))
    z3_facts.append(f"facts_complete = {str(facts_complete).lower()}")

    # R3-1：直接被动方不需要金额即可判为 3。
    passive_rule = And(direct, passive)
    # R3-2 至 R3-4：主动方必须是完整事实，且金额达到其唯一适用门槛。
    financial_rule = And(
        complete,
        direct,
        active,
        financial,
        amount_known,
        amount_fen >= _yuan_to_fen(FINANCIAL_THRESHOLD),
    )
    state_rule = And(
        complete,
        direct,
        active,
        industrial,
        state_owned,
        amount_known,
        amount_fen >= _yuan_to_fen(STATE_INDUSTRIAL_THRESHOLD),
    )
    private_rule = And(
        complete,
        direct,
        active,
        industrial,
        private_owned,
        amount_known,
        amount_fen >= _yuan_to_fen(PRIVATE_INDUSTRIAL_THRESHOLD),
    )
    # level2 不是“默认值”：只有完整且未命中任何 R3 规则时才成立。
    solver.add(level3 == Or(passive_rule, financial_rule, state_rule, private_rule))
    solver.add(level2 == And(complete, Not(level3)))

    # 先确认已知事实本身没有矛盾；矛盾时不再试图给出业务等级。
    if solver.check() == unsat:
        return LogicDecision(
            level=ImportanceValue.NEEDS_REVIEW,
            rule_id="REVIEW",
            explanation="案件事实彼此矛盾，Z3无法建立一致模型",
            z3_facts=z3_facts,
            missing_or_conflicting_facts=facts.missing_or_conflicting_facts,
        )

    # “蕴含”表示所有满足当前事实的可能世界都为该等级，而不是存在某一种可能。
    level3_entailed = _is_entailed(solver, level3)
    level2_entailed = _is_entailed(solver, level2)
    if level3_entailed and level2_entailed:
        return LogicDecision(
            level=ImportanceValue.NEEDS_REVIEW,
            rule_id="REVIEW",
            explanation="等级2和等级3同时成立，规则结果冲突",
            z3_facts=z3_facts,
            missing_or_conflicting_facts=facts.missing_or_conflicting_facts,
        )
    if level3_entailed:
        rule_id, explanation = _level3_reason(facts)
        return LogicDecision(
            level=ImportanceValue.LEVEL_3,
            rule_id=rule_id,
            explanation=explanation,
            z3_facts=z3_facts,
            missing_or_conflicting_facts=[],
        )
    if level2_entailed:
        return LogicDecision(
            level=ImportanceValue.LEVEL_2,
            rule_id="R2-1",
            explanation=_level2_reason(facts),
            z3_facts=z3_facts,
            missing_or_conflicting_facts=[],
        )
    missing = facts.missing_or_conflicting_facts or ["现有事实不能唯一证明等级2或等级3"]
    return LogicDecision(
        level=ImportanceValue.NEEDS_REVIEW,
        rule_id="REVIEW",
        explanation="判断所需事实缺失、冲突或跨越规则门槛",
        z3_facts=z3_facts,
        missing_or_conflicting_facts=missing,
    )


# 【函数卡｜业务规则｜辅助函数，可后读】_bind_role
# 作用：把已归纳的角色状态写成 Z3 布尔事实，并同步记录可读轨迹。
def _bind_role(solver, role, direct, passive, active, other, facts: list[str]) -> None:
    """把已归纳的角色状态写成 Z3 布尔事实，并同步记录可读轨迹。

    ``BOTH`` 保留同案同时主动、被动的事实；规则层会因被动方成立而优先命中
    R3-1。``UNKNOWN`` 不强行补值，使 Z3 正确返回无法唯一证明。
    """

    mapping = {
        NormalizedRole.BOTH: (True, True, True, False),
        NormalizedRole.PASSIVE: (True, True, False, False),
        NormalizedRole.ACTIVE: (True, False, True, False),
        NormalizedRole.OTHER: (True, False, False, True),
    }
    values = mapping.get(role)
    if values is None:
        facts.append("role = unknown")
        return
    names = ("direct", "passive", "active", "other")
    # 四个布尔变量一起绑定，避免只绑定“被动”而遗留其他角色为任意值。
    for variable, name, value in zip(
        (direct, passive, active, other), names, values, strict=True
    ):
        solver.add(variable == BoolVal(value))
        facts.append(f"{name} = {str(value).lower()}")


# 【函数卡｜业务规则｜辅助函数，可后读】_bind_subject_type
# 作用：把输入提供的主体类型写入 Z3；缺失时保留 unknown，不让程序猜测。
def _bind_subject_type(solver, subject_type, financial, industrial, facts: list[str]) -> None:
    """把输入提供的主体类型写入 Z3；缺失时保留 unknown，不让程序猜测。"""

    if subject_type == SubjectType.FINANCIAL:
        solver.add(financial, Not(industrial))
        facts.append("subject_type = 金融机构")
    elif subject_type == SubjectType.INDUSTRIAL:
        solver.add(industrial, Not(financial))
        facts.append("subject_type = 产业公司")
    else:
        facts.append("subject_type = unknown")


# 【函数卡｜业务规则｜辅助函数，可后读】_bind_ownership
# 作用：把产业公司股东背景写入 Z3；金融机构未提供背景不影响其规则。
def _bind_ownership(
    solver,
    background,
    state_owned,
    private_owned,
    facts: list[str],
) -> None:
    """把产业公司股东背景写入 Z3；金融机构未提供背景不影响其规则。"""

    if background == ShareholderBackground.STATE_OWNED:
        solver.add(state_owned, Not(private_owned))
        facts.append("shareholder_background = 国有企业")
    elif background == ShareholderBackground.PRIVATE:
        solver.add(private_owned, Not(state_owned))
        facts.append("shareholder_background = 民营企业")
    else:
        facts.append("shareholder_background = unknown")


# 【函数卡｜业务规则｜建议阅读】_facts_are_complete
# 作用：判断案件是否具备自动判定等级 2 的必要事实。
def _facts_are_complete(facts: CaseFacts) -> bool:
    """判断案件是否具备自动判定等级 2 的必要事实。

    被动方和其他明确角色不依赖金额即可完整；主动方则必须有“主体本人明确
    诉请总额”，并且金融机构要有主体类型、产业公司还要有股东背景。非直接
    当事人已在流水线阶段转人工确认，不会进入此函数的完整事实分支。
    """

    if facts.role in {
        NormalizedRole.BOTH,
        NormalizedRole.PASSIVE,
        NormalizedRole.OTHER,
    }:
        return True
    if facts.role != NormalizedRole.ACTIVE or facts.amount is None:
        return False
    if facts.subject_type == SubjectType.FINANCIAL:
        return True
    if facts.subject_type == SubjectType.INDUSTRIAL:
        return facts.shareholder_background in {
            ShareholderBackground.STATE_OWNED,
            ShareholderBackground.PRIVATE,
        }
    return False


# 【函数卡｜业务规则｜建议阅读】_is_entailed
# 作用：验证某个表达式是否被当前事实必然推出。
def _is_entailed(solver: Solver, expression) -> bool:
    """验证某个表达式是否被当前事实必然推出。

    方法：临时加入 ``Not(expression)``。若此时无解，说明反例不存在，原表达式
    才是真正被证明；若仍有解，则存在反例，不能自动采用该等级。
    """

    solver.push()
    solver.add(Not(expression))
    result = solver.check() == unsat
    solver.pop()
    return result


# 【函数卡｜业务规则｜辅助函数，可后读】_level3_reason
# 作用：把已证明的等级 3 回译为命中规则编号和业务语言理由。
def _level3_reason(facts: CaseFacts) -> tuple[str, str]:
    """把已证明的等级 3 回译为命中规则编号和业务语言理由。"""

    if facts.role in {NormalizedRole.BOTH, NormalizedRole.PASSIVE}:
        return "R3-1", "主体在案件中属于被动角色"
    if facts.subject_type == SubjectType.FINANCIAL:
        return "R3-2", "主体属于金融机构、在案件中是主动角色，诉请金额达到5000万元"
    if facts.shareholder_background == ShareholderBackground.STATE_OWNED:
        return "R3-3", "主体属于国有产业公司、在案件中是主动角色，诉请金额达到1000万元"
    return "R3-4", "主体属于民营产业公司、在案件中是主动角色，诉请金额达到300万元"


# 【函数卡｜业务规则｜辅助函数，可后读】_level2_reason
# 作用：把已证明的等级 2 按角色补充为更易读的业务解释。
def _level2_reason(facts: CaseFacts) -> str:
    """把已证明的等级 2 按角色补充为更易读的业务解释。"""

    if facts.role == NormalizedRole.OTHER:
        return "主体是第三人、案外人等其他明确角色，没有命中等级3规则"
    if facts.role == NormalizedRole.ACTIVE:
        return "主体是主动角色，但该案件诉请金额未达到对应等级3门槛"
    return "案件事实完整，但没有命中任何等级3规则"


# 【函数卡｜业务规则｜辅助函数，可后读】_yuan_to_fen
# 作用：把元转为分对应的整数，供 Z3 ``Int`` 比较，避免小数精度问题。
def _yuan_to_fen(value: Decimal) -> int:
    """把元转为分对应的整数，供 Z3 ``Int`` 比较，避免小数精度问题。"""

    return int((value * Decimal("100")).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


# =============================================================================
# 第7部分：完整判定流水线
#
# 阅读方法：先看类卡/函数卡，再看函数开头的详细说明；函数内部只关注关键转折。
# =============================================================================

import re
from collections import Counter


# 这些词是最终给人阅读时允许使用的具体司法身份。最长的词排在前面，避免
# “原审被告”被过早截成“被告”。它们只用于展示和证据核验，不改变 Z3 的角色分组。
_ROLE_WORDS = {
    RoleGroup.PASSIVE: ("原审被告", "被申请人", "被执行人", "被告"),
    RoleGroup.ACTIVE: ("申请执行人", "原审原告", "申请人", "原告"),
    RoleGroup.OTHER: ("第三人", "案外人"),
    RoleGroup.AMBIGUOUS: ("再审申请人", "被上诉人", "上诉人"),
}

# 最终理由展示完整业务条件，而不仅是内部规则编号。数值门槛仍只由金额模块和
# Z3 计算，这里只是把已经命中的规则翻译给人阅读。
_RULE_CONTENT = {
    "R3-1": "当主体作为被告、被申请人、被执行人或原审被告等被动方参与诉讼时，重要性等级为3",
    "R3-2": "当主体作为原告、申请人、申请执行人或原审原告等主动方，且主体为金融机构、正文明确写出主体本人诉请总额不少于5000万元时，重要性等级为3",
    "R3-3": "当主体作为原告、申请人、申请执行人或原审原告等主动方，且主体为国有企业背景的产业公司、正文明确写出主体本人诉请总额不少于1000万元时，重要性等级为3",
    "R3-4": "当主体作为原告、申请人、申请执行人或原审原告等主动方，且主体为民营企业背景的产业公司、正文明确写出主体本人诉请总额不少于300万元时，重要性等级为3",
    "R2-1": "当案件所需角色、主体属性和金额事实均已核验，且没有命中任何等级3规则时，重要性等级为2",
    "REVIEW": "当角色、主体属性、金额或案件归属等判断所需事实缺失或冲突时，不自动给出等级，需人工确认",
}


# 【类卡｜主流程｜建议重点阅读】JudicialLitigationPipeline
# 作用：处理一条舆情并产出公开结果与调试轨迹。
class JudicialLitigationPipeline:
    """处理一条舆情并产出公开结果与调试轨迹。

    参数：``backend`` 可注入真实第三方模型后端或测试替身；``confidence_threshold``
    是术语和谓词被接受的最低置信度，默认 0.75。
    输出：``PipelineResult``，包含四字段 ``final`` 和完整 ``trace``。
    依赖：LLM 后端、证据模块、金额模块和 Z3 规则模块。
    限制：发生接口、超时或结构解析错误时不重新猜等级，统一返回人工确认。
    """

    # 【函数卡｜主流程｜辅助函数，可后读】__init__
    # 作用：保存可替换的 LLM 后端和统一置信度阈值。
    def __init__(
        self,
        backend: LLMBackend | None = None,
        confidence_threshold: float = 0.75,
    ) -> None:
        """保存可替换的 LLM 后端和统一置信度阈值。

        未传入 ``backend`` 时才创建 ``LLMTokenBackend``；这样非司法标签或离线
        测试可以注入假后端，不必读取密钥或发起网络请求。
        """

        self.backend = backend or LLMTokenBackend()
        self.confidence_threshold = confidence_threshold

    # 【函数卡｜主流程｜建议重点阅读】run
    # 作用：执行一条新闻的完整判定流程。
    def run(self, news: NewsInput) -> PipelineResult:
        """执行一条新闻的完整判定流程。

        参数：已通过 ``NewsInput`` 结构校验的舆情。
        返回：公开四字段结果和调试轨迹。
        数据流：非司法标签短路；司法诉讼才依次经过两次 LLM、证据过滤、金额、
        Z3 和整篇汇总。任何技术异常会写进 ``technical_error`` 并转人工确认。
        """

        # 标签短路必须在创建文章、调用模型和建立 Z3 前完成，避免无关事件消耗 API。
        if news.normalized_event_label != "司法诉讼":
            return self._non_judicial_result(news)

        # trace 预先创建：即使第一步接口失败，也能留下模型名和技术失败位置。
        trace = PipelineTrace(
            model=getattr(self.backend, "model", DEFAULT_MODEL),
            confidence_threshold=self.confidence_threshold,
            terms=None,
            predicates=None,
            evidence_issues=[],
            case_results=[],
            technical_error=None,
        )
        # ArticleText 统一管理标题/正文，后续每条证据都通过它做逐字回查。
        article = ArticleText(title=news.title, body=news.body)
        try:
            # 第一步只提取候选术语；sanitize_terms 会淘汰无原文证据或低置信度记录。
            raw_terms = self.backend.extract_terms(news)
            terms, term_issues = sanitize_terms(
                raw_terms,
                article,
                self.confidence_threshold,
            )
            trace.terms = terms
            trace.evidence_issues.extend(term_issues)

            # 第二步只判断预定义谓词；它只能引用第一步保留下来的案件和金额编号。
            raw_predicates = self.backend.classify_predicates(news, terms)
            predicates, predicate_issues = sanitize_predicates(
                raw_predicates,
                terms,
                article,
                self.confidence_threshold,
            )
            trace.predicates = predicates
            trace.evidence_issues.extend(predicate_issues)
            # 金额与规则按案件独立运行，多案件的最终取舍留给 _aggregate。
            trace.case_results = self._evaluate_cases(news, terms, predicates, trace)
            final = self._aggregate(news, terms, trace.case_results)
            return PipelineResult(final=final, trace=trace)
        except Exception as exc:
            # 技术异常与业务事实不足不同：前者不能假装成“规则判断为 2”。
            error = _short_error(exc)
            trace.technical_error = error
            final = FinalOutput(
                事件标签=news.event_label,
                重要性等级=ImportanceValue.NEEDS_REVIEW,
                舆情摘要=_fallback_summary(news),
                判断理由=f"技术处理失败（{error}），未形成业务等级，需人工确认。",
            )
            return PipelineResult(final=final, trace=trace)

    # 【函数卡｜主流程｜建议重点阅读】_evaluate_cases
    # 作用：对已识别的每个案件独立完成角色、金额和 Z3 判定。
    def _evaluate_cases(self, news, terms, predicates, trace) -> list[CaseLogicTrace]:
        """对已识别的每个案件独立完成角色、金额和 Z3 判定。

        参数：新闻权威属性、有效术语、有效谓词和待写入的调试轨迹。
        返回：每个 ``case_id`` 对应的一条 ``CaseLogicTrace``。
        规则：要求每案恰有一组谓词；主动方缺少“主体本人明确诉请总额”时不把
        金额送入 Z3；被动方即使金额缺失也可通过 R3-1 判为等级 3。
        """

        # 先计数而非直接覆盖字典：重复谓词是数据冲突，不能“以后来的为准”。
        predicate_counts = Counter(item.case_id for item in predicates.cases)
        predicate_by_case = {item.case_id: item for item in predicates.cases}
        results: list[CaseLogicTrace] = []

        # 每案独立处理，正是“不同案件金额绝不相加”的第一道隔离边界。
        for case in terms.cases:
            # 未找到输入主体的有效原文指代时，不能仅凭模型谓词认定主体直接涉诉。
            if not terms.subject_mentions:
                results.append(
                    _review_trace(case.case_id, ["第一步没有识别出目标主体的有效直接指代"])
                )
                continue
            if predicate_counts[case.case_id] != 1:
                problem = (
                    "第二步没有返回该案件的谓词"
                    if predicate_counts[case.case_id] == 0
                    else "第二步为同一案件返回了多组谓词"
                )
                results.append(_review_trace(case.case_id, [problem]))
                continue

            # 先从正反谓词归纳角色，再由金额模块只接收当前 case_id 中、明确属于
            # 输入主体本人的诉请总额；本金和利息等分项不会被相加。
            case_predicates = predicate_by_case[case.case_id]
            role, role_issues = _derive_role(case_predicates)
            # 具体角色词只从已过滤的角色术语、已核验谓词证据或可在原文找到的
            # 标准角色词中取得；它只影响最终措辞，不参与等级计算。
            verified_role_text = _verified_role_text(
                news,
                terms,
                case_predicates,
                role,
            )
            amount_result = normalize_case_amount(
                case.case_id,
                terms.amounts,
                predicates.amount_relations,
            )
            # 缺失/冲突说明同时传入 Z3 决策和调试轨迹，方便人工知道为什么停下。
            missing = list(role_issues)
            missing.extend(_required_fact_issues(news, role, case_predicates, amount_result))
            # 主动方只有“存在主体本人明确诉请总额”谓词为真时，金额范围才有资格
            # 参与门槛比较；避免仅凭案件中出现的其他金额自动定级。
            logic_amount = amount_result.interval
            if role == NormalizedRole.ACTIVE and _pair_state(
                case_predicates.has_explicit_target_claim_total,
                case_predicates.no_explicit_target_claim_total_stated,
            ) is not True:
                logic_amount = None

            # Z3 只看到已校验事实，不读取原文、也不会替 LLM 补充缺失信息。
            decision = evaluate_case(
                CaseFacts(
                    case_id=case.case_id,
                    role=role,
                    subject_type=news.subject_type,
                    shareholder_background=news.shareholder_background,
                    amount=logic_amount,
                    missing_or_conflicting_facts=missing,
                )
            )
            results.append(
                CaseLogicTrace(
                    case_id=case.case_id,
                    role=role,
                    verified_role_text=verified_role_text,
                    level=decision.level,
                    rule_id=decision.rule_id,
                    explanation=decision.explanation,
                    z3_facts=decision.z3_facts,
                    amounts=amount_result.traces,
                    missing_or_conflicting_facts=decision.missing_or_conflicting_facts,
                )
            )

        # 没有有效案件不是等级 2，而是缺少规则核验对象，需要人工确认。
        if not terms.cases:
            trace.evidence_issues.append("第一步没有识别出可核验的诉讼案件")
        return results

    # 【函数卡｜主流程｜建议重点阅读】_aggregate
    # 作用：按固定优先级把多个案件汇总为整篇等级。
    def _aggregate(
        self,
        news: NewsInput,
        terms: TermExtractionResult,
        case_results: list[CaseLogicTrace],
    ) -> FinalOutput:
        """按固定优先级把多个案件汇总为整篇等级。

        参数：原始新闻、有效术语、逐案 Z3 结果。
        返回：仅含四字段的 ``FinalOutput``。
        优先级：任一案件明确为 3 → 整篇为 3；否则任一案件需人工确认 → 整篇
        人工确认；否则全部完整且均非 3 → 整篇为 2。
        """

        # 等级 3 是最高等级；即使另一案件未知，也不影响整篇“至少为 3”的事实。
        level3 = next(
            (item for item in case_results if item.level == ImportanceValue.LEVEL_3),
            None,
        )
        if level3 is not None:
            return FinalOutput(
                事件标签=news.event_label,
                重要性等级=ImportanceValue.LEVEL_3,
                舆情摘要=_case_summary(news, terms, level3),
                判断理由=_final_reason(news, level3),
            )

        # 只有在不存在等级 3 后，未知/冲突案件才阻止整篇自动给等级 2。
        review = next(
            (
                item
                for item in case_results
                if item.level == ImportanceValue.NEEDS_REVIEW
            ),
            None,
        )
        if review is not None or not case_results:
            missing = (
                review.missing_or_conflicting_facts
                if review is not None
                else ["未识别出能够核验的独立诉讼案件"]
            )
            missing_text = "；".join(dict.fromkeys(missing))
            return FinalOutput(
                事件标签=news.event_label,
                重要性等级=ImportanceValue.NEEDS_REVIEW,
                舆情摘要=(
                    _case_summary(news, terms, review)
                    if review is not None
                    else _fallback_summary(news)
                ),
                判断理由=_review_reason(news, review, missing_text),
            )

        # 能走到这里说明所有案件已确定且均未命中 R3；任选一案生成可读摘要即可。
        decisive = case_results[0]
        return FinalOutput(
            事件标签=news.event_label,
            重要性等级=ImportanceValue.LEVEL_2,
            舆情摘要=_case_summary(news, terms, decisive),
            判断理由=_final_reason(news, decisive),
        )

    # 【函数卡｜主流程｜辅助函数，可后读】_non_judicial_result
    # 作用：为非司法标签构造不调用 LLM 和 Z3 的固定返回。
    def _non_judicial_result(self, news: NewsInput) -> PipelineResult:
        """为非司法标签构造不调用 LLM 和 Z3 的固定返回。

        目的：规则库范围之外的事件不应被误写成低重要性，也不应产生无意义的
        模型费用。``trace`` 保持为空，明确表示没有进入司法判定链路。
        """

        final = FinalOutput(
            事件标签=news.event_label,
            重要性等级=ImportanceValue.NO_RULE,
            舆情摘要=_fallback_summary(news),
            判断理由="输入事件标签不是司法诉讼，当前规则库未覆盖",
        )
        trace = PipelineTrace(
            model=getattr(self.backend, "model", DEFAULT_MODEL),
            confidence_threshold=self.confidence_threshold,
            terms=None,
            predicates=None,
            evidence_issues=[],
            case_results=[],
            technical_error=None,
        )
        return PipelineResult(final=final, trace=trace)


# 【函数卡｜主流程｜建议重点阅读】_derive_role
# 作用：把直接当事人、主动、被动三对谓词归纳为唯一角色状态。
def _derive_role(case: CasePredicateSet) -> tuple[NormalizedRole, list[str]]:
    """把直接当事人、主动、被动三对谓词归纳为唯一角色状态。

    返回：可送入 Z3 的 ``NormalizedRole`` 及冲突/缺失说明。
    规则：直接当事人否定与主动/被动肯定同时出现时视为冲突；同案主动、被动
    都为真时保留 ``BOTH``，后续按被动规则 R3-1 优先；上诉人等歧义角色转人工。
    """

    # 每对互补谓词先压缩为 True、False 或 None，None 代表仍然未知或仍有冲突。
    direct = _pair_state(case.is_direct_party, case.is_not_direct_party)
    passive = _pair_state(case.is_passive_party, case.is_not_passive_party)
    active = _pair_state(case.is_active_party, case.is_not_active_party)
    issues: list[str] = []

    if direct is False and (passive is True or active is True):
        return NormalizedRole.UNKNOWN, ["直接当事人谓词与角色谓词冲突"]
    if direct is False:
        return NormalizedRole.UNKNOWN, ["已明确证明输入主体不是该案件的直接诉讼当事人"]
    if direct is not True:
        return NormalizedRole.UNKNOWN, ["无法确认主体是否为该案件的直接诉讼当事人"]
    if passive is True and active is True:
        return NormalizedRole.BOTH, []
    if passive is True:
        return NormalizedRole.PASSIVE, []
    if active is True:
        return NormalizedRole.ACTIVE, []
    if (
        passive is False
        and active is False
        and case.role_group == RoleGroup.OTHER
    ):
        return NormalizedRole.OTHER, []
    if case.role_group == RoleGroup.AMBIGUOUS:
        issues.append("只有上诉人、被上诉人或再审申请人等歧义角色，无法还原原审身份")
    else:
        issues.append("无法确定主体在案件中属于主动、被动还是其他角色")
    return NormalizedRole.UNKNOWN, issues


# 【函数卡｜主流程｜建议阅读】_pair_state
# 作用：将一正一反两个谓词还原为三值布尔状态。
def _pair_state(positive: PredicateValue, negative: PredicateValue) -> bool | None:
    """将一正一反两个谓词还原为三值布尔状态。

    例如正向 true 或反向 false 都证明“是”；正向 false 或反向 true 都证明
    “不是”。两边同时指向相反答案，或都 unknown 时返回 ``None``。
    """

    positive_true = (
        positive.value == TruthValue.TRUE or negative.value == TruthValue.FALSE
    )
    negative_true = (
        negative.value == TruthValue.TRUE or positive.value == TruthValue.FALSE
    )
    if positive_true and not negative_true:
        return True
    if negative_true and not positive_true:
        return False
    return None


# 【函数卡｜主流程｜建议阅读】_required_fact_issues
# 作用：列出主动角色自动判定所缺少的必要事实。
def _required_fact_issues(
    news: NewsInput,
    role: NormalizedRole,
    case: CasePredicateSet,
    amount: CaseAmountResult,
) -> list[str]:
    """列出主动角色自动判定所缺少的必要事实。

    被动和其他明确角色不依赖金额门槛，直接返回空列表；主动角色则要求主体
    类型、产业公司股东背景、主体本人明确诉请总额谓词和可归一化金额。明确非
    直接当事人已在角色归纳阶段转为人工确认。
    """

    # 这些角色不能通过金额规则命中 R3-2 至 R3-4，因此金额缺失不阻塞其判断。
    if role in {
        NormalizedRole.BOTH,
        NormalizedRole.PASSIVE,
        NormalizedRole.OTHER,
    }:
        return []
    issues: list[str] = []
    if role == NormalizedRole.UNKNOWN:
        return issues
    if news.subject_type is None:
        issues.append("主动角色缺少主体类型")
    elif news.subject_type.value == "产业公司" and news.shareholder_background is None:
        issues.append("产业公司缺少股东背景")

    has_total = _pair_state(
        case.has_explicit_target_claim_total,
        case.no_explicit_target_claim_total_stated,
    )
    if has_total is not True:
        issues.append("主动角色缺少主体本人明确诉请总额事实")
    if amount.interval is None:
        issues.extend(amount.issues or ["主体本人明确诉请总额无法归一化或无法关联到本案件"])
    return list(dict.fromkeys(issues))


# 【函数卡｜主流程｜辅助函数，可后读】_review_trace
# 作用：为缺少唯一谓词集合的案件生成统一的人工确认轨迹。
def _review_trace(case_id: str, issues: list[str]) -> CaseLogicTrace:
    """为缺少唯一谓词集合的案件生成统一的人工确认轨迹。"""

    return CaseLogicTrace(
        case_id=case_id,
        role=NormalizedRole.UNKNOWN,
        verified_role_text=None,
        level=ImportanceValue.NEEDS_REVIEW,
        rule_id="REVIEW",
        explanation="案件缺少唯一、完整的谓词集合",
        z3_facts=[],
        amounts=[],
        missing_or_conflicting_facts=issues,
    )


# 【函数卡｜主流程｜辅助函数，可后读】_case_summary
# 作用：用已核验术语和决定性案件拼出摘要，不额外调用 LLM。
def _case_summary(
    news: NewsInput,
    terms: TermExtractionResult,
    result: CaseLogicTrace | None,
) -> str:
    """用已核验术语和决定性案件拼出摘要，不额外调用 LLM。

    优先使用案由、阶段和诉请总额；没有相应术语时退回案件文本或标题/正文。
    这样摘要中的业务事实全部可以回溯到前面的有效术语或输入字段。
    """

    if result is None:
        return _fallback_summary(news)
    # 只找当前决定性案件，避免把另一案件的案由、阶段或金额写进摘要。
    case = next((item for item in terms.cases if item.case_id == result.case_id), None)
    case_text = case.text if case else "相关诉讼案件"
    cause = _term_text(terms, result.case_id, TermType.CASE_CAUSE)
    stage = _term_text(terms, result.case_id, TermType.STAGE)
    role_prefix = _summary_role_prefix(result)
    parts = [f"{news.subject.strip()}{role_prefix}涉及{cause or case_text}"]
    if stage:
        parts.append(stage)
    if result.amounts:
        # 只有经过“主体本人明确诉请总额”资格核验的金额会出现在轨迹中。
        parts.append(f"文中明确诉请总额为{result.amounts[0].original_text}")
    return "，".join(parts) + "。"


# 【函数卡｜主流程｜建议重点阅读】_verified_role_text
# 作用：从已通过证据检查的内容中找出可展示的具体司法角色词。
def _verified_role_text(
    news: NewsInput,
    terms: TermExtractionResult,
    case: CasePredicateSet,
    role: NormalizedRole,
) -> str | None:
    """返回被告、原告、第三人或上诉人等具体角色词，而不只返回主动/被动。

    优先扫描第一步已经逐字回查的 ``ROLE`` 术语和第二步已经逐字回查的谓词
    证据；同案主动、被动都成立时返回“原告和被告”。歧义角色一定人工确认，
    但若模型的角色词也确实在原文中出现，仍展示给人工核对。这个函数不影响
    Z3 定级，因此没有可展示角色时不会偷偷猜测或改变等级。
    """

    # 两类来源都已经过证据模块过滤，优先用于最终文本，避免把模型的概括词写出。
    sources = [
        term.text
        for term in terms.other_terms
        if term.case_id == case.case_id and term.term_type == TermType.ROLE
    ]
    sources.extend(
        value.evidence_quote or ""
        for value in (
            case.is_passive_party,
            case.is_not_passive_party,
            case.is_active_party,
            case.is_not_active_party,
        )
        if value.value != TruthValue.UNKNOWN
    )

    def find(group: RoleGroup) -> str | None:
        return next(
            (
                word
                for source in sources
                if (word := _role_word_in_text(source, group)) is not None
            ),
            None,
        )

    if role == NormalizedRole.BOTH:
        active = find(RoleGroup.ACTIVE)
        passive = find(RoleGroup.PASSIVE)
        return f"{active}和{passive}" if active and passive else active or passive
    if role == NormalizedRole.PASSIVE:
        return find(RoleGroup.PASSIVE)
    if role == NormalizedRole.ACTIVE:
        return find(RoleGroup.ACTIVE)
    if role == NormalizedRole.OTHER:
        return find(RoleGroup.OTHER)

    # 歧义角色不是自动等级事实，却应在人工确认结果里按原文具体展示。
    if case.role_group == RoleGroup.AMBIGUOUS and case.role_text:
        raw_role = case.role_text.strip()
        if raw_role in (news.title + news.body):
            return _role_word_in_text(raw_role, RoleGroup.AMBIGUOUS)
    return None


# 【函数卡｜主流程｜辅助函数，可后读】_role_word_in_text
# 作用：在一段可回查文本中找出某类标准角色词。
def _role_word_in_text(text: str, group: RoleGroup) -> str | None:
    """按固定角色词典查找具体司法身份；词典顺序保证长词优先。"""

    for word in _ROLE_WORDS.get(group, ()):
        # “被申请人”和“再审申请人”都含有“申请人”，但分别属于被动和歧义
        # 角色，不能被字符串包含关系误写成主动方申请人。
        candidate = text
        if group == RoleGroup.ACTIVE and word == "申请人":
            candidate = candidate.replace("被申请人", "").replace("再审申请人", "")
        if word in candidate:
            return word
    return None


# 【函数卡｜主流程｜辅助函数，可后读】_summary_role_prefix
# 作用：把具体角色词改写为摘要中的短语。
def _summary_role_prefix(result: CaseLogicTrace) -> str:
    """优先输出“作为被告”等具体角色；仅在没有证据词时退回旧的概括措辞。"""

    if result.verified_role_text:
        return (
            f"同时作为{result.verified_role_text}"
            if result.role == NormalizedRole.BOTH
            else f"作为{result.verified_role_text}"
        )
    return {
        NormalizedRole.BOTH: "同时具有主动和被动身份",
        NormalizedRole.PASSIVE: "作为被动方",
        NormalizedRole.ACTIVE: "作为主动方",
        NormalizedRole.OTHER: "作为其他诉讼参与方",
        NormalizedRole.UNKNOWN: "诉讼角色尚不明确",
    }[result.role]


# 【函数卡｜主流程｜辅助函数，可后读】_role_sentence
# 作用：生成判断理由开头的具体角色陈述。
def _role_sentence(news: NewsInput, result: CaseLogicTrace) -> str:
    """生成“主体甲公司在案件中作为被告”等可读事实句。"""

    subject = news.subject.strip()
    if result.verified_role_text:
        return (
            f"主体{subject}在案件中同时作为{result.verified_role_text}"
            if result.role == NormalizedRole.BOTH
            else f"主体{subject}在案件中作为{result.verified_role_text}"
        )
    return f"主体{subject}在案件中的具体诉讼角色未能从已核验事实中确认"


# 【函数卡｜主流程｜建议重点阅读】_final_reason
# 作用：把具体角色、规则完整条件和本案满足事实拼成最终判断理由。
def _final_reason(news: NewsInput, result: CaseLogicTrace) -> str:
    """展示已被 Z3 唯一证明的 R3/R2 规则，不在这里重新做金额或等级计算。"""

    rule = _RULE_CONTENT[result.rule_id]
    role_sentence = _role_sentence(news, result)
    amount_text = (
        f"；正文明确写出的主体本人诉请总额为{result.amounts[0].original_text}"
        if result.amounts
        else ""
    )
    if result.rule_id == "R3-1":
        facts = f"本案已核验主体是直接当事人，且具体身份为{result.verified_role_text or '被动方'}"
    elif result.rule_id == "R3-2":
        facts = f"本案已核验主体类型为金融机构{amount_text}，达到5000万元门槛"
    elif result.rule_id == "R3-3":
        facts = f"本案已核验主体为国有企业背景的产业公司{amount_text}，达到1000万元门槛"
    elif result.rule_id == "R3-4":
        facts = f"本案已核验主体为民营企业背景的产业公司{amount_text}，达到300万元门槛"
    else:
        facts = f"本案所需事实均已核验；{result.explanation}"
    return (
        f"{role_sentence}。命中规则{result.rule_id}：{rule}。"
        f"{facts}，因此整篇舆情的重要性等级为{result.level.value}。"
    )


# 【函数卡｜主流程｜辅助函数，可后读】_review_reason
# 作用：说明需要人工确认时的具体角色（若有）和 REVIEW 停止规则。
def _review_reason(
    news: NewsInput,
    result: CaseLogicTrace | None,
    missing_text: str,
) -> str:
    """将不确定性明确写成 REVIEW 规则和缺失/冲突事实，不伪装成自动等级。"""

    role_prefix = f"{_role_sentence(news, result)}。" if result is not None else ""
    return (
        f"{role_prefix}规则REVIEW：{_RULE_CONTENT['REVIEW']}。"
        f"当前规则无法唯一确定等级：{missing_text}，需人工确认。"
    )


# 【函数卡｜主流程｜辅助函数，可后读】_term_text
# 作用：从某案件的辅助术语中取第一个指定类型文本，例如案由或阶段。
def _term_text(
    terms: TermExtractionResult,
    case_id: str,
    term_type: TermType,
) -> str | None:
    """从某案件的辅助术语中取第一个指定类型文本，例如案由或阶段。"""

    item = next(
        (
            term
            for term in terms.other_terms
            if term.case_id == case_id and term.term_type == term_type
        ),
        None,
    )
    return item.text if item else None


# 【函数卡｜主流程｜辅助函数，可后读】_fallback_summary
# 作用：在无法形成案件摘要时，使用标题或正文前 120 个字符作为保底摘要。
def _fallback_summary(news: NewsInput, limit: int = 120) -> str:
    """在无法形成案件摘要时，使用标题或正文前 120 个字符作为保底摘要。

    会压缩连续空白，避免从网页复制的换行使最终 JSON 难以阅读。
    """

    source = news.title.strip() or news.body.strip()
    compact = re.sub(r"\s+", " ", source)
    return compact if len(compact) <= limit else compact[:limit] + "……"


# 【函数卡｜主流程｜辅助函数，可后读】_short_error
# 作用：把异常压缩为可公开显示的短文本，避免泄漏长请求内容或敏感配置。
def _short_error(exc: Exception) -> str:
    """把异常压缩为可公开显示的短文本，避免泄漏长请求内容或敏感配置。"""

    message = str(exc).replace("\n", " ").strip()
    if len(message) > 260:
        message = message[:257] + "..."
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


# =============================================================================
# 第8部分：单条舆情命令行入口
#
# 阅读方法：先看类卡/函数卡，再看函数开头的详细说明；函数内部只关注关键转折。
# =============================================================================

import argparse
import json
import os
import sys
from pathlib import Path

from pydantic import ValidationError


# 【函数卡｜运行入口｜辅助函数，可后读】build_parser
# 作用：声明命令行参数，不执行模型调用。
def build_parser() -> argparse.ArgumentParser:
    """声明命令行参数，不执行模型调用。

    返回：配置完成的 ``ArgumentParser``。
    限制：``--model`` 与 ``--api-base-url`` 只改变第三方调用配置，不会绕过输入
    校验或规则核验。密钥没有命令行参数，避免它出现在终端历史中。
    """

    parser = argparse.ArgumentParser(
        description="司法诉讼舆情重要性教学版：LLM理解文本，Z3核验规则",
    )
    parser.add_argument("input", nargs="?", help="单条JSON文件；省略时从标准输入读取")
    parser.add_argument(
        "--debug-output",
        help="可选：把完整教学调试轨迹保存为JSON文件",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("LLM_TOKEN_MODEL", DEFAULT_MODEL),
        help=f"模型名称（默认：{DEFAULT_MODEL}）",
    )
    parser.add_argument(
        "--api-base-url",
        default=os.getenv("LLM_TOKEN_API_BASE_URL", DEFAULT_API_BASE_URL),
        help=f"第三方 API 地址（默认：{DEFAULT_API_BASE_URL}）",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"单次第三方请求超时秒数（默认：{DEFAULT_TIMEOUT_SECONDS:g}）",
    )
    return parser


# 【函数卡｜运行入口｜建议阅读】run_single_main
# 作用：读取一条 JSON，运行流水线并把公开结果打印到标准输出。
def run_single_main(argv: list[str] | None = None) -> int:
    """读取一条 JSON，运行流水线并把公开结果打印到标准输出。

    参数：可选参数列表；为 ``None`` 时使用真实命令行参数。
    返回：成功为 0，输入 JSON 或字段校验失败为 2。
    副作用：仅在 ``--debug-output`` 被指定时写入调试 JSON；实际 LLM 调用由
    流水线中的司法标签判断决定，非司法输入不会读取密钥或调用接口。
    """

    args = build_parser().parse_args(argv)
    # 先完成文件读取和 Pydantic 校验，避免无效 JSON 进入模型调用。
    try:
        payload = _read_json(args.input)
        news = NewsInput.model_validate(payload)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        print(f"输入校验失败：{exc}", file=sys.stderr)
        return 2

    # 将命令行模型配置交给后端；业务规则仍固定在流水线和 Z3 模块中。
    backend = LLMTokenBackend(
        model=args.model,
        api_base_url=args.api_base_url,
        timeout_seconds=args.timeout_seconds,
    )
    result = JudicialLitigationPipeline(backend=backend).run(news)
    print(
        json.dumps(
            result.final.model_dump(by_alias=True, mode="json"),
            ensure_ascii=False,
            indent=2,
        )
    )
    if args.debug_output:
        # 调试轨迹可能包含原文证据和技术信息，因此只在用户明确要求时落盘。
        debug_path = Path(args.debug_output).expanduser()
        debug_path.parent.mkdir(parents=True, exist_ok=True)
        debug_path.write_text(
            result.trace.model_dump_json(indent=2),
            encoding="utf-8",
        )
    return 0


# 【函数卡｜运行入口｜辅助函数，可后读】_read_json
# 作用：从指定 UTF-8 文件或标准输入读取一条 JSON 值。
def _read_json(path: str | None) -> object:
    """从指定 UTF-8 文件或标准输入读取一条 JSON 值。

    限制：这里只负责读取和 JSON 反序列化；字段语义由 ``NewsInput`` 校验。
    """

    if path:
        return json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    return json.load(sys.stdin)


# =============================================================================
# 第9部分：教学合并版单条入口
#
# 本文件只演示单条舆情；开发集和盲测集请使用 experiments/run_evaluation.py。
# =============================================================================

# 【函数卡｜统一入口｜建议重点阅读】main
# 作用：将参数交给单条舆情演示入口。
def main(argv: list[str] | None = None) -> int:
    """运行教学合并版的单条舆情演示。

    参数：省略时读取真实命令行参数，也可由测试传入参数列表。
    返回：单条运行入口的退出码。
    用户可见效果：只处理一条 JSON；批量评测不会从本文件启动。
    """

    return run_single_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
