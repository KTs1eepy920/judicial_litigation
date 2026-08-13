"""司法诉讼重要性判定的统一数据合同。

本模块只定义“数据长什么样”，不调用模型、不比较金额、也不决定等级。
核心判定模块通过这些 Pydantic 模型交换数据，因此输入字段、LLM 返回字段和
调试轨迹不会各自使用不同的字段名。

适用场景：读取单条新闻 JSON、约束两步 LLM 的结构化输出，以及保存 Z3 核验
过程。开发集、盲测集和人工标准答案属于实验层，定义在 ``experiments`` 中。
字段中的中文别名是对外 JSON 使用的名称；Python 代码内部仍使用英文属性名，
便于维护。
"""

from __future__ import annotations

from enum import Enum
from pydantic import BaseModel, ConfigDict, Field, model_validator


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


class SubjectType(str, Enum):
    """输入主体的权威分类，决定主动角色案件使用哪条金额门槛。"""

    FINANCIAL = "金融机构"
    INDUSTRIAL = "产业公司"


class ShareholderBackground(str, Enum):
    """产业公司的权威股东背景；金融机构可不提供此字段。"""

    STATE_OWNED = "国有企业"
    PRIVATE = "民营企业"


class ImportanceValue(str, Enum):
    """公开结果允许出现的全部重要性状态。

    当前司法模块只自动产生等级 2、3；非司法标签和事实不完整分别使用
    两种文字状态，避免把未知事实误判为低等级。
    """

    LEVEL_2 = "2"
    LEVEL_3 = "3"
    NO_RULE = "无对应事件规则"
    NEEDS_REVIEW = "需人工确认"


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

    @property
    def normalized_event_label(self) -> str:
        """返回去掉首尾空格后的事件标签，专供“是否司法诉讼”精确比较。

        对外输出仍保留 ``event_label`` 原文本，避免无意改写用户输入。
        """

        return self.event_label.strip()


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


class EvidenceSource(str, Enum):
    """一段证据来自标题还是正文，用于逐字回查。"""

    TITLE = "title"
    BODY = "body"


class EvidenceMatchMode(str, Enum):
    """原文证据的匹配方式，只允许精确或格式标准化后的匹配。"""

    EXACT = "原文精确匹配"
    NORMALIZED = "格式标准化匹配"
    MISSING = "未匹配"
    NON_BODY = "非正文证据"


class TraceIssueCategory(str, Enum):
    """内部轨迹中区分业务证据、规则边界和技术故障的原因类别。"""

    EVIDENCE_MISSING = "evidence_missing"
    RULE_AMBIGUOUS = "rule_ambiguous"
    TECHNICAL_FAILURE = "technical_failure"


class EvidenceValidationRecord(BaseModel):
    """一次证据回查的结果，供日志说明是精确匹配还是格式标准化匹配。"""

    stage: str
    item: str
    source: EvidenceSource | None
    match_mode: EvidenceMatchMode
    passed: bool
    detail: str


class TraceIssue(BaseModel):
    """一条内部问题记录；不会进入对外四字段结果。"""

    category: TraceIssueCategory
    detail: str


class TermType(str, Enum):
    """第一步 LLM 可以抽取的术语类别。"""

    SUBJECT = "subject"
    CASE = "litigation_case"
    AMOUNT = "amount"
    CASE_CAUSE = "case_cause"
    STAGE = "stage"
    ROLE = "role"
    OTHER = "other"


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


class CaseMention(BaseModel):
    """第一步识别出的一个独立诉讼案件。

    ``case_id`` 只能使用 ``case_数字`` 格式。同一文章的案件必须分开编号，
    后续金额归属和 Z3 核验才能避免跨案混算。``text`` 仅是给人阅读的案件展示
    名称；案件是否存在只由 ``evidence_quote`` 的正文证据决定。
    """

    case_id: str = Field(pattern=r"^case_[0-9]+$")
    text: str = Field(min_length=1)
    source: EvidenceSource
    evidence_quote: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


class AmountMention(BaseModel):
    """第一步识别出的一个原文金额，不等于它已经可用于门槛判断。

    ``amount_id`` 的作用是为原文中的每一笔金额建立可追溯索引：一篇新闻可能
    同时出现诉请、判决、注册资本和其他案件金额，第二步必须能明确指出究竟在
    核验哪一笔。金额是否属于当前案件、是否是输入主体本人的明确诉请总额，要到
    第二步的 ``AmountRelation`` 中确认；本对象只保存原文和可回查证据。
    """

    amount_id: str = Field(pattern=r"^amount_[0-9]+$")
    text: str = Field(min_length=1)
    source: EvidenceSource
    context_quote: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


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


class TruthValue(str, Enum):
    """开放世界下的三值事实：真、假、原文不足以判断。"""

    TRUE = "true"
    FALSE = "false"
    UNKNOWN = "unknown"


class PredicateValue(BaseModel):
    """一个预定义谓词及其证据。

    ``unknown`` 可以没有证据；``true`` 和 ``false`` 则必须给出可定位到标题或
    正文的证据。注意：false 表示“原文证明不成立”，不是“原文没提到”。
    """

    value: TruthValue
    evidence_quote: str | None
    source: EvidenceSource | None
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def known_value_needs_evidence(self) -> "PredicateValue":
        """强制已判断真假的谓词附带证据来源，阻止无依据自动定级。"""

        if self.value != TruthValue.UNKNOWN:
            if not self.evidence_quote or self.source is None:
                raise ValueError("true/false 谓词必须提供原文证据和来源")
        return self


class RoleGroup(str, Enum):
    """LLM 对角色原文的初步分组；最终角色仍需正反谓词共同核验。"""

    PASSIVE = "passive"
    ACTIVE = "active"
    OTHER = "other"
    AMBIGUOUS = "ambiguous"
    UNKNOWN = "unknown"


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


class AmountRelation(BaseModel):
    """第二步给出的“金额—案件”归属关系。

    ``amount_id`` 是第一步编号的原文金额；``case_id`` 是待核验的案件。
    只有“属于当前案件”及“正文明确写出它是输入主体本人的诉请总额”两组
    谓词都成立时，金额模块才会使用这条记录。本金、利息、违约金等分项即使
    属于该案，也不能由程序相加成新总额。
    """

    case_id: str
    amount_id: str
    amount_belongs_to_case: PredicateValue
    amount_does_not_belong_to_case: PredicateValue
    is_explicit_target_claim_total: PredicateValue
    is_not_explicit_target_claim_total: PredicateValue


class ActiveCaseClaimFact(BaseModel):
    """一个已确认主动案件的“主体本人明确诉请总额”事实。

    这项事实与金额列表分开保存：即使正文没有可用金额，模型也必须明确说明
    是“明确不存在”还是“无法判断”，程序不能把空列表误当成低金额。
    """

    case_id: str
    has_explicit_target_claim_total: PredicateValue
    no_explicit_target_claim_total_stated: PredicateValue


class ActiveAmountExtractionResult(BaseModel):
    """仅针对已核验为主动方的案件返回金额和金额关系。"""

    amounts: list[AmountMention]
    case_claim_facts: list[ActiveCaseClaimFact]
    amount_relations: list[AmountRelation]

    @model_validator(mode="after")
    def ids_must_be_unique(self) -> "ActiveAmountExtractionResult":
        amount_ids = [item.amount_id for item in self.amounts]
        case_ids = [item.case_id for item in self.case_claim_facts]
        relation_keys = [
            (item.case_id, item.amount_id) for item in self.amount_relations
        ]
        if len(amount_ids) != len(set(amount_ids)):
            raise ValueError("amount_id 必须唯一")
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("case_claim_facts 的 case_id 必须唯一")
        if len(relation_keys) != len(set(relation_keys)):
            raise ValueError("同一案件与金额只能返回一条关系")
        return self


class PredicateExtractionResult(BaseModel):
    """第二步“谓词判断”的结构化输出，按案件保存谓词和金额关系。"""

    cases: list[CasePredicateSet]
    amount_relations: list[AmountRelation]


class CaseRolePredicateSet(BaseModel):
    """一次调用中返回的、仅与主体角色有关的案件谓词。

    与 ``CasePredicateSet`` 相比，本对象刻意不包含金额和诉请总额字段。金额只在
    目标主体已被核验为主动方后，才由第二次模型调用处理。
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


class CaseRoleExtractionResult(BaseModel):
    """第一次模型调用同时返回案件、主体和角色候选事实。

    它不含金额字段，因此被告案件可在本地证据核验后直接结束；只有主动案件会
    再进入金额调用。``article_id`` 由程序覆盖为本地生成的稳定编号。
    """

    article_id: str = Field(pattern=r"^article_[0-9a-f]{12}$")
    subject_mentions: list[TermMention]
    cases: list[CaseMention]
    other_terms: list[TermMention]
    case_roles: list[CaseRolePredicateSet]

    @model_validator(mode="after")
    def ids_must_be_unique(self) -> "CaseRoleExtractionResult":
        case_ids = [item.case_id for item in self.cases]
        mention_ids = [item.mention_id for item in self.subject_mentions + self.other_terms]
        role_case_ids = [item.case_id for item in self.case_roles]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("case_id 必须唯一")
        if len(mention_ids) != len(set(mention_ids)):
            raise ValueError("mention_id 必须唯一")
        if len(role_case_ids) != len(set(role_case_ids)):
            raise ValueError("case_roles 的 case_id 必须唯一")
        return self

class NormalizedRole(str, Enum):
    """经正反谓词核验后，供规则引擎使用的最终角色状态。"""

    BOTH = "both"
    PASSIVE = "passive"
    ACTIVE = "active"
    OTHER = "other"
    UNKNOWN = "unknown"


class AmountStatus(str, Enum):
    """金额归一化的确定性状态。

    当前只接受正文明确给出的单一人民币总额。任何非精确、纯外币或无法解析的
    金额均不能自动比较。
    """

    EXACT = "exact"
    APPROXIMATE = "approximate"
    FOREIGN = "foreign"
    INVALID = "invalid"
    MISSING = "missing"


class NormalizedAmountTrace(BaseModel):
    """一笔合格的“主体本人明确诉请总额”被程序解析后的调试记录。"""

    amount_id: str
    original_text: str
    status: AmountStatus
    amount_yuan: str | None
    explanation: str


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


class PipelineTrace(BaseModel):
    """整篇文章的完整教学调试轨迹。

    ``technical_error`` 专门记录接口、超时或结构解析问题，避免这些技术失败
    被误写成业务结论。``evidence_validation`` 记录每条原文回查的匹配方式；
    ``issue_classification`` 用固定类别区分证据缺失、规则歧义和技术故障。
    ``raw_terms`` 和 ``raw_predicates`` 保留模型原始结构，``terms`` 和
    ``predicates`` 则是证据校验后的可用结果。
    """

    model: str
    confidence_threshold: float
    raw_terms: TermExtractionResult | None
    terms: TermExtractionResult | None
    raw_predicates: PredicateExtractionResult | None
    predicates: PredicateExtractionResult | None
    evidence_issues: list[str]
    evidence_validation: list[EvidenceValidationRecord] = Field(default_factory=list)
    issue_classification: list[TraceIssue] = Field(default_factory=list)
    case_results: list[CaseLogicTrace]
    technical_error: str | None
    raw_active_amounts: ActiveAmountExtractionResult | None = None
    active_amounts: ActiveAmountExtractionResult | None = None
    raw_amount_predicates: PredicateExtractionResult | None = None
    amount_predicates: PredicateExtractionResult | None = None
    passive_short_circuit_case_ids: list[str] = Field(default_factory=list)
    amount_step_executed: bool = False

    raw_case_roles: CaseRoleExtractionResult | None = None
    case_roles: CaseRoleExtractionResult | None = None

class PipelineResult(BaseModel):
    """流水线内部返回值：公开结果加上仅供调试的轨迹。"""

    final: FinalOutput
    trace: PipelineTrace
