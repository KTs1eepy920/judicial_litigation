"""第三方 LLM Token 平台的模型调用封装层。

本模块只负责两次文本理解和本地 Pydantic 结构校验：第一次提取术语，第二次
判断谓词。它通过 LLM Token 平台提供的 OpenAI 兼容 ``Chat Completions``
HTTP 接口调用 ``deepseek-v4-flash-ga-260731``，但不使用 OpenAI 的 API 或 Python SDK。

模型只能返回候选事实；金额比较、证据逐字回查和最终重要性等级仍分别由后续
程序和 Z3 规则完成。第三方接口返回的文本也必须再次通过本地 JSON 与 Pydantic
校验，不能因为模型声称“已结构化”就直接进入业务规则。
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, MutableMapping, Protocol, TypeVar
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pydantic import BaseModel, ValidationError

from .models import (
    ActiveAmountExtractionResult,
    CaseRoleExtractionResult,
    NewsInput,
    PredicateExtractionResult,
    TermExtractionResult,
)
from .prompts import (
    ACTIVE_AMOUNT_SYSTEM_PROMPT,
    CASE_ROLE_SYSTEM_PROMPT,
    PREDICATE_SYSTEM_PROMPT,
    TERM_SYSTEM_PROMPT,
    build_active_amount_user_prompt,
    build_case_role_user_prompt,
    build_predicate_user_prompt,
    build_term_user_prompt,
    make_article_id,
)


API_KEY_ENV = "LLM_TOKEN_API_KEY"
API_BASE_URL_ENV = "LLM_TOKEN_API_BASE_URL"
MODEL_ENV = "LLM_TOKEN_MODEL"
TIMEOUT_ENV = "LLM_TOKEN_TIMEOUT_SECONDS"
PROJECT_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"

_FALLBACK_API_BASE_URL = "https://ark.cn-beijing.volces.com/api/coding/v3"
_FALLBACK_MODEL = "deepseek-v4-flash-ga-260731"
_FALLBACK_TIMEOUT_SECONDS = 120.0
_PROJECT_ENV_KEYS = {API_KEY_ENV, API_BASE_URL_ENV, MODEL_ENV, TIMEOUT_ENV}

# 火山方舟错误码文档将 HTTP 状态码、错误码和 Request ID 作为排障依据。
# 这里只重试明确可能恢复的网络/服务端错误；权限、参数和额度问题不会重复扣费重试。
_MAX_REQUEST_ATTEMPTS = 3
_RETRY_DELAY_SECONDS = (1.0, 2.0)
_RETRIABLE_HTTP_STATUS_CODES = {408, 429, 500, 502, 503, 504}
_NON_RETRIABLE_ERROR_CODE_PARTS = (
    "authentication",
    "authorization",
    "forbidden",
    "invalid",
    "notfound",
    "permission",
    "quota",
    "unauthorized",
)


@dataclass(frozen=True)
class LLMRequestError(RuntimeError):
    """第三方请求失败的已脱敏信息，供重试和评测日志使用。

    不保留原始错误正文、请求头、API Key 或 Prompt；只保留火山方舟错误码文档中
    可用于定位的 HTTP 状态、错误码、Request ID 和简短错误摘要。
    """

    message: str
    error_kind: str
    http_status: int | None = None
    provider_error_code: str | None = None
    request_id: str | None = None
    retry_after_seconds: float | None = None
    retriable: bool = False

    def __post_init__(self) -> None:
        RuntimeError.__init__(self, self.message)


@dataclass(frozen=True)
class RequestLogEntry:
    """一次模型 HTTP 尝试的安全日志，不包含输入内容或鉴权信息。"""

    stage: str
    attempt: int
    outcome: str
    elapsed_seconds: float
    error_kind: str | None = None
    http_status: int | None = None
    provider_error_code: str | None = None
    request_id: str | None = None
    error_message: str | None = None
    retry_after_seconds: float | None = None
    retry_delay_seconds: float | None = None
    will_retry: bool = False

    def to_dict(self) -> dict[str, object]:
        """使用中文字段导出，便于直接写入评测调试日志。"""

        return {
            "阶段": self.stage,
            "第几次尝试": self.attempt,
            "结果": self.outcome,
            "耗时秒数": round(self.elapsed_seconds, 3),
            "错误类型": self.error_kind,
            "HTTP状态码": self.http_status,
            "服务端错误码": self.provider_error_code,
            "请求ID": self.request_id,
            "安全错误摘要": self.error_message,
            "Retry-After秒数": self.retry_after_seconds,
            "本次重试等待秒数": self.retry_delay_seconds,
            "是否继续重试": self.will_retry,
        }


def load_env_file(
    path: Path = PROJECT_ENV_PATH,
    environ: MutableMapping[str, str] | None = None,
) -> None:
    """读取项目根目录的四项模型配置，已有终端环境变量优先。"""

    if not path.is_file():
        return
    target = os.environ if environ is None else environ
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line.removeprefix("export ").lstrip()
        if "=" not in line:
            raise RuntimeError(f"{path.name}第{line_number}行格式错误，应为 KEY=VALUE")
        key, value = line.split("=", 1)
        key = key.strip()
        if key not in _PROJECT_ENV_KEYS:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        if key not in target:
            target[key] = value


def _configured_text(name: str, fallback: str) -> str:
    value = os.getenv(name, "").strip()
    return value or fallback


def _configured_timeout() -> float:
    value = os.getenv(TIMEOUT_ENV, "").strip()
    if not value:
        return _FALLBACK_TIMEOUT_SECONDS
    try:
        timeout = float(value)
    except ValueError as exc:
        raise RuntimeError(f"{TIMEOUT_ENV}必须是秒数，例如120") from exc
    if timeout <= 0:
        raise RuntimeError(f"{TIMEOUT_ENV}必须大于0")
    return timeout


# 模块导入时只读取项目根目录这一份 .env；终端中已存在的同名变量不会被覆盖。
load_env_file()
DEFAULT_API_BASE_URL = _configured_text(API_BASE_URL_ENV, _FALLBACK_API_BASE_URL)
DEFAULT_MODEL = _configured_text(MODEL_ENV, _FALLBACK_MODEL)
DEFAULT_TIMEOUT_SECONDS = _configured_timeout()

# 允许离线测试注入一个假的 HTTP 发送函数，避免测试真的连接第三方平台。
HTTPPost = Callable[[str, dict[str, str], bytes, float], bytes]
ModelT = TypeVar("ModelT", bound=BaseModel)


@dataclass(frozen=True)
class TokenUsageSnapshot:
    """模型后端截至当前时点累计收到的Token用量。"""

    request_count: int = 0
    reported_request_count: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def delta_from(self, earlier: "TokenUsageSnapshot") -> "TokenUsageSnapshot":
        """计算两次快照之间发生的单条案例用量。"""

        return TokenUsageSnapshot(
            request_count=self.request_count - earlier.request_count,
            reported_request_count=(
                self.reported_request_count - earlier.reported_request_count
            ),
            prompt_tokens=self.prompt_tokens - earlier.prompt_tokens,
            completion_tokens=self.completion_tokens - earlier.completion_tokens,
            total_tokens=self.total_tokens - earlier.total_tokens,
        )


class LLMProcessingError(RuntimeError):
    """可安全展示给使用者的模型处理错误。

    参数：``stage`` 标明初始化、第一步或第二步；``message`` 是已脱敏的短错误。
    作用：让流水线把技术失败明确转换为人工确认，而不是把接口异常伪装成业务
    等级判断。
    """

    def __init__(self, stage: str, message: str) -> None:
        """组合失败阶段和已脱敏信息，生成统一异常文本。"""

        super().__init__(f"{stage}失败：{message}")
        self.stage = stage


class LLMBackend(Protocol):
    """LLM 后端的最小接口约定，便于注入真实模型或测试替身。

    实现者必须提供模型名、案件识别、角色判断和原告案件金额识别；流水线不
    依赖具体的第三方平台，也不依赖测试中的假对象如何实现。
    """

    model: str

    def extract_case_roles(self, news: NewsInput) -> CaseRoleExtractionResult:
        """一次抽取主体、案件及逐案角色事实。"""

        ...

    def extract_terms(self, news: NewsInput) -> TermExtractionResult:
        """根据一条新闻抽取主体、案件和角色术语。"""

        ...

    def classify_predicates(
        self,
        news: NewsInput,
        terms: TermExtractionResult,
    ) -> PredicateExtractionResult:
        """根据新闻和有效术语，逐案判断主体角色互补谓词。"""

        ...


    def extract_active_amounts(
        self,
        news: NewsInput,
        terms: TermExtractionResult,
        active_case_ids: list[str],
    ) -> ActiveAmountExtractionResult:
        """只为已确认主动方的案件抽取金额、金额关系和总额事实。"""

        ...


class LLMTokenBackend:
    """调用 LLM Token 平台的 Chat Completions 接口，并在本地校验 JSON。

    参数：模型名、Base URL、超时秒数；密钥默认只从 ``LLM_TOKEN_API_KEY``
    环境变量读取。``http_post`` 仅为离线单元测试预留，正常运行不需要传入。
    输出：``TermExtractionResult`` 或 ``PredicateExtractionResult``。
    依赖：第三方平台的 ``/chat/completions`` 接口和本机环境变量。
    限制：该平台教程已说明使用 Chat Completions，但未在其教程中承诺 Pydantic
    Structured Outputs。因此程序把 JSON Schema 写进提示词，并在本地再次解析。
    模型拒绝、网络超时、密钥缺失或格式不符都会抛出 ``LLMProcessingError``，
    上层会安全降级为“需人工确认”。
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_base_url: str = DEFAULT_API_BASE_URL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        api_key: str | None = None,
        http_post: HTTPPost | None = None,
    ) -> None:
        """保存第三方接口配置，不在构造时读取密钥或发起网络请求。

        这样非司法标签会在流水线前置拦截，不会因为未配置密钥而失败，也不会
        消耗第三方额度。
        """

        self.model = model
        self.api_base_url = api_base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._api_key = api_key
        self._http_post = http_post or _post_json
        self._request_count = 0
        self._reported_request_count = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._total_tokens = 0
        self._request_logs: list[RequestLogEntry] = []

    def usage_snapshot(self) -> TokenUsageSnapshot:
        """返回累计用量快照；不包含密钥、提示词或模型回复正文。"""

        return TokenUsageSnapshot(
            request_count=self._request_count,
            reported_request_count=self._reported_request_count,
            prompt_tokens=self._prompt_tokens,
            completion_tokens=self._completion_tokens,
            total_tokens=self._total_tokens,
        )

    def request_log_snapshot(self) -> tuple[dict[str, object], ...]:
        """返回安全请求日志快照，供评测器按案例写入独立调试文件。

        每条日志只包含阶段、状态码、错误码、Request ID、耗时与重试决策；不会
        包含 API Key、Authorization、原始请求、模型回复或新闻全文。
        """

        return tuple(entry.to_dict() for entry in self._request_logs)

    def preflight(self) -> None:
        """用极小请求确认当前 Key、地址、模型和响应格式可用。

        该请求不会进入术语、谓词、证据或 Z3 流程。只在评测开始前执行一次；失败
        时评测器会保存安全错误日志并停止，避免四条案例全部因同一配置失败。
        """

        raw_response = self._send_chat_request(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": "请仅回复 READY。"}],
            },
            stage="接口预检",
        )
        self._record_usage(raw_response)
        _extract_chat_content(raw_response, "接口预检")

    def extract_case_roles(self, news: NewsInput) -> CaseRoleExtractionResult:
        """一次返回案件、主体与角色候选事实，并在本地校验其结构。"""

        try:
            payload = self._request_json_object(
                system_prompt=CASE_ROLE_SYSTEM_PROMPT,
                user_prompt=build_case_role_user_prompt(news),
                response_model=CaseRoleExtractionResult,
                stage="第一步案件、主体与角色确认",
            )
            result = CaseRoleExtractionResult.model_validate(payload)
        except LLMProcessingError:
            raise
        except ValidationError as exc:
            raise LLMProcessingError(
                "第一步案件、主体与角色确认", "返回 JSON 不符合案件、主体与角色数据结构"
            ) from exc
        except Exception as exc:
            raise LLMProcessingError("第一步案件、主体与角色确认", _safe_error(exc)) from exc
        return result.model_copy(update={"article_id": make_article_id(news)})

    def extract_terms(self, news: NewsInput) -> TermExtractionResult:
        """调用第一步提示词，返回案件、金额和其他术语的结构化结果。

        参数：一条输入新闻。
        返回：本地 Pydantic 校验后的 ``TermExtractionResult``。
        数据规则：程序会覆盖模型回传的 ``article_id``，以本地稳定编号为准，
        防止模型改写文章标识。
        """

        try:
            payload = self._request_json_object(
                system_prompt=TERM_SYSTEM_PROMPT,
                user_prompt=build_term_user_prompt(news),
                response_model=TermExtractionResult,
                stage="第一步案件与主体识别",
            )
            result = TermExtractionResult.model_validate(payload)
        except LLMProcessingError:
            raise
        except ValidationError as exc:
            raise LLMProcessingError("第一步案件与主体识别", "返回 JSON 不符合术语数据结构") from exc
        except Exception as exc:
            raise LLMProcessingError("第一步案件与主体识别", _safe_error(exc)) from exc
        return result.model_copy(update={"article_id": make_article_id(news)})

    def classify_predicates(
        self,
        news: NewsInput,
        terms: TermExtractionResult,
    ) -> PredicateExtractionResult:
        """调用第二步提示词，逐案返回互补谓词和金额归属关系。

        参数：原始新闻及第一步已过滤的术语表。
        返回：本地 Pydantic 校验后的 ``PredicateExtractionResult``。
        限制：本方法不检查证据真伪；证据逐字回查仍由 ``evidence.py`` 完成。
        """

        try:
            payload = self._request_json_object(
                system_prompt=PREDICATE_SYSTEM_PROMPT,
                user_prompt=build_predicate_user_prompt(news, terms),
                response_model=PredicateExtractionResult,
                stage="第二步角色判断",
            )
            return PredicateExtractionResult.model_validate(payload)
        except LLMProcessingError:
            raise
        except ValidationError as exc:
            raise LLMProcessingError("第二步角色判断", "返回 JSON 不符合谓词数据结构") from exc
        except Exception as exc:
            raise LLMProcessingError("第二步角色判断", _safe_error(exc)) from exc

    def extract_active_amounts(
        self,
        news: NewsInput,
        terms: TermExtractionResult,
        active_case_ids: list[str],
    ) -> ActiveAmountExtractionResult:
        """调用第二次提示词，只返回已确认主动案件的金额事实。"""

        try:
            payload = self._request_json_object(
                system_prompt=ACTIVE_AMOUNT_SYSTEM_PROMPT,
                user_prompt=build_active_amount_user_prompt(news, terms, active_case_ids),
                response_model=ActiveAmountExtractionResult,
                stage="第二次原告案件金额识别",
            )
            return ActiveAmountExtractionResult.model_validate(payload)
        except LLMProcessingError:
            raise
        except ValidationError as exc:
            raise LLMProcessingError(
                "第二次原告案件金额识别", "返回 JSON 不符合金额数据结构"
            ) from exc
        except Exception as exc:
            raise LLMProcessingError("第二次原告案件金额识别", _safe_error(exc)) from exc

    def request_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[ModelT],
        stage: str,
    ) -> ModelT:
        """执行一次独立的结构化模型调用，并校验其返回。

        这是给评测实验等独立场景使用的通用入口。它只负责“发送一次请求并把
        JSON 校验成指定模型”，不执行术语、谓词、证据、金额或 Z3 业务逻辑。
        因而调用者仍可清楚地控制一次调用的业务含义。
        """

        try:
            payload = self._request_json_object(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=response_model,
                stage=stage,
            )
            return response_model.model_validate(payload)
        except LLMProcessingError:
            raise
        except ValidationError as exc:
            raise LLMProcessingError(stage, "返回 JSON 不符合数据结构") from exc
        except Exception as exc:
            raise LLMProcessingError(stage, _safe_error(exc)) from exc

    def _request_json_object(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[BaseModel],
        stage: str,
    ) -> dict[str, Any]:
        """发送一次 Chat Completions 请求，并取回模型输出的 JSON 对象。

        参数：两段提示词、期待的数据模型和当前步骤名称。
        返回：尚待 Pydantic 业务模型校验的 Python 字典。
        数据流：Pydantic Schema → 系统提示词 → HTTP JSON 请求 → choices[0] 文本
        → JSON 对象。Schema 只约束输出字段，不参与任何重要性判断。
        限制：不发送 ``reasoning`` 或厂商私有参数，避免把原 OpenAI 专用参数带到
        第三方接口；也不依赖未被该平台教程确认的服务端 Structured Outputs。
        """

        # 把当前 Pydantic 模型的真实字段定义随提示词发送，避免靠模型“猜”嵌套 JSON。
        # 这是额外一层格式约束；返回后仍必须经过 model_validate 才算可用。
        schema = response_model.model_json_schema()
        structured_system_prompt = (
            f"{system_prompt}\n\n"
            "# 严格输出格式\n"
            "只能返回一个合法 JSON 对象，不要 Markdown 代码块、解释性文字或等级结论。\n"
            "字段名、嵌套层级、枚举取值和必填项必须符合以下 JSON Schema：\n"
            + json.dumps(schema, ensure_ascii=False)
        )
        request_payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": structured_system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        raw_response = self._send_chat_request(request_payload, stage=stage)

        self._record_usage(raw_response)
        content = _extract_chat_content(raw_response, stage)
        return _parse_json_object(content, stage)

    def _send_chat_request(
        self,
        request_payload: dict[str, object],
        *,
        stage: str,
    ) -> bytes:
        """发送一个 Chat 请求，并仅对临时错误进行有限重试。

        每次实际 HTTP 尝试都会计入 ``request_count`` 和安全请求日志。429、5xx、
        超时和网络中断至多尝试三次；401/403、参数错误和额度耗尽不会重试。
        """

        request_body = json.dumps(request_payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._get_api_key()}",
            "Content-Type": "application/json",
        }
        endpoint = f"{self.api_base_url}/chat/completions"
        for attempt in range(1, _MAX_REQUEST_ATTEMPTS + 1):
            attempt_started = time.perf_counter()
            self._request_count += 1
            try:
                response = self._http_post(
                    endpoint,
                    headers,
                    request_body,
                    self.timeout_seconds,
                )
            except Exception as exc:
                request_error = _as_request_error(exc)
                will_retry = request_error.retriable and attempt < _MAX_REQUEST_ATTEMPTS
                retry_delay = _retry_delay_seconds(request_error, attempt) if will_retry else None
                self._request_logs.append(
                    RequestLogEntry(
                        stage=stage,
                        attempt=attempt,
                        outcome="失败",
                        elapsed_seconds=time.perf_counter() - attempt_started,
                        error_kind=request_error.error_kind,
                        http_status=request_error.http_status,
                        provider_error_code=request_error.provider_error_code,
                        request_id=request_error.request_id,
                        error_message=request_error.message,
                        retry_after_seconds=request_error.retry_after_seconds,
                        retry_delay_seconds=retry_delay,
                        will_retry=will_retry,
                    )
                )
                if will_retry:
                    assert retry_delay is not None
                    time.sleep(retry_delay)
                    continue
                raise LLMProcessingError(stage, request_error.message) from exc

            self._request_logs.append(
                RequestLogEntry(
                    stage=stage,
                    attempt=attempt,
                    outcome="成功",
                    elapsed_seconds=time.perf_counter() - attempt_started,
                )
            )
            return response

        # 循环总会在 return 或 raise 处结束；这行只让类型检查器知道返回完整。
        raise AssertionError("模型请求重试循环意外结束")

    def _record_usage(self, raw_response: bytes) -> None:
        """累计第三方响应中的标准 ``usage``；缺失时保持已知Token不变。"""

        try:
            response = json.loads(raw_response.decode("utf-8"))
            usage = response.get("usage")
        except (UnicodeDecodeError, json.JSONDecodeError, AttributeError):
            return
        if not isinstance(usage, dict):
            return

        prompt_tokens = _non_negative_int(usage.get("prompt_tokens"))
        completion_tokens = _non_negative_int(usage.get("completion_tokens"))
        total_tokens = _non_negative_int(usage.get("total_tokens"))
        if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
            total_tokens = prompt_tokens + completion_tokens
        if total_tokens is None:
            return

        self._reported_request_count += 1
        self._prompt_tokens += prompt_tokens or 0
        self._completion_tokens += completion_tokens or 0
        self._total_tokens += total_tokens

    def _get_api_key(self) -> str:
        """在真正请求前读取密钥，并检查是否为空。

        返回：只用于本次 HTTP 请求的密钥字符串。
        安全限制：密钥不写入代码、输入 JSON、调试轨迹或异常文本；``api_key``
        参数只服务于自动化测试，正常使用请配置本机环境变量。
        """

        api_key = self._api_key or os.getenv(API_KEY_ENV, "")
        if not api_key.strip():
            raise LLMProcessingError("模型初始化", f"未配置环境变量 {API_KEY_ENV}")
        return api_key.strip()


def _post_json(url: str, headers: dict[str, str], body: bytes, timeout: float) -> bytes:
    """用 Python 标准库向第三方接口发送 JSON 请求。

    参数：完整 URL、HTTP 头、UTF-8 JSON 字节和超时秒数。
    返回：接口原始响应字节。
    依赖：Python 标准库 ``urllib``，因此项目不需要安装第三方平台 SDK。
    异常：HTTP 失败只从响应中挑选错误码、Request ID 和短错误摘要，不保存原始
    错误正文、请求头、API Key、Prompt 或新闻全文。由调用方决定是否重试。
    """

    request = Request(url, data=body, headers=headers, method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.read()
    except HTTPError as exc:
        raise _http_request_error(exc, headers) from exc
    except TimeoutError as exc:
        raise LLMRequestError(
            "请求超时",
            error_kind="超时",
            retriable=True,
        ) from exc
    except URLError as exc:
        raise LLMRequestError(
            "无法连接第三方接口，请检查网络、Base URL 或本机网络权限",
            error_kind="网络",
            retriable=True,
        ) from exc
    except OSError as exc:
        # RemoteDisconnected、连接被重置等会以 OSError 子类形式从 urllib 冒出。
        raise LLMRequestError(
            "第三方接口连接中断",
            error_kind="网络",
            retriable=True,
        ) from exc


def _http_request_error(exc: HTTPError, headers: dict[str, str]) -> LLMRequestError:
    """把 HTTPError 转成安全、可判断是否重试的错误对象。"""

    raw_error_body = _read_error_body(exc)
    payload = _try_parse_json_object(raw_error_body)
    provider_error_code = _find_error_text(
        payload,
        ("error", "code"),
        ("code",),
        ("ResponseMetadata", "Error", "Code"),
    )
    provider_message = _find_error_text(
        payload,
        ("error", "message"),
        ("message",),
        ("ResponseMetadata", "Error", "Message"),
    )
    request_id = _find_error_text(
        payload,
        ("request_id",),
        ("requestId",),
        ("RequestId",),
        ("error", "request_id"),
        ("ResponseMetadata", "RequestId"),
    ) or _header_value(exc, "x-tt-logid", "x-request-id", "request-id")
    retry_after = _parse_retry_after(_header_value(exc, "retry-after"))
    safe_message = _safe_remote_message(provider_message, headers)
    parts = [f"第三方接口返回 HTTP {exc.code}"]
    if provider_error_code:
        parts.append(f"错误码={provider_error_code}")
    if request_id:
        parts.append(f"请求ID={request_id}")
    if safe_message:
        parts.append(f"说明={safe_message}")
    return LLMRequestError(
        "；".join(parts),
        error_kind="HTTP",
        http_status=exc.code,
        provider_error_code=provider_error_code,
        request_id=request_id,
        retry_after_seconds=retry_after,
        retriable=_is_retriable_http_error(exc.code, provider_error_code),
    )


def _read_error_body(exc: HTTPError) -> bytes:
    """读取错误体仅供提取允许字段；异常时不把原文带入日志。"""

    try:
        return exc.read()
    except OSError:
        return b""


def _try_parse_json_object(raw: bytes) -> dict[str, object]:
    """安全解析第三方错误 JSON；格式不符时按空对象处理。"""

    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _find_error_text(
    payload: dict[str, object],
    *paths: tuple[str, ...],
) -> str | None:
    """仅从白名单路径读取错误码、错误说明和 Request ID。"""

    for path in paths:
        current: object = payload
        for key in path:
            if not isinstance(current, dict):
                break
            current = current.get(key)
        else:
            if isinstance(current, (str, int)) and not isinstance(current, bool):
                text = str(current).strip()
                if text:
                    return _compact_log_text(text, 160)
    return None


def _header_value(exc: HTTPError, *names: str) -> str | None:
    """不写入全部响应头，只读取排障所需的白名单字段。"""

    for name in names:
        value = exc.headers.get(name) if exc.headers is not None else None
        if value:
            return _compact_log_text(value, 160)
    return None


def _parse_retry_after(value: str | None) -> float | None:
    """仅接受秒数形式的 Retry-After，避免把未知日期格式当成等待时间。"""

    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return min(max(seconds, 0.0), 30.0)


def _safe_remote_message(value: str | None, headers: dict[str, str]) -> str | None:
    """压缩服务端说明，并隐藏可能被回显的 Bearer Key。"""

    if not value:
        return None
    api_key = headers.get("Authorization", "").removeprefix("Bearer ").strip()
    text = value.replace(api_key, "<API_KEY已隐藏>") if api_key else value
    text = re.sub(r"(?i)(bearer\s+)[^\s,;]+", r"\1<API_KEY已隐藏>", text)
    return _compact_log_text(text, 240)


def _compact_log_text(value: str, limit: int) -> str:
    """把日志字段限制为单行短文本，避免把远端正文写入本地文件。"""

    compact = " ".join(value.split())
    return compact if len(compact) <= limit else compact[: limit - 1] + "…"


def _is_retriable_http_error(status: int, provider_error_code: str | None) -> bool:
    """按状态码和错误码区分临时故障与无需重试的配置/额度问题。"""

    if status not in _RETRIABLE_HTTP_STATUS_CODES:
        return False
    code = (provider_error_code or "").lower()
    return not any(part in code for part in _NON_RETRIABLE_ERROR_CODE_PARTS)


def _as_request_error(exc: Exception) -> LLMRequestError:
    """把测试替身或未包装异常转为同一种安全错误结构。"""

    if isinstance(exc, LLMRequestError):
        return exc
    if isinstance(exc, TimeoutError):
        return LLMRequestError("请求超时", error_kind="超时", retriable=True)
    if isinstance(exc, URLError) or isinstance(exc, OSError):
        return LLMRequestError("第三方接口连接中断", error_kind="网络", retriable=True)
    return LLMRequestError(_safe_error(exc), error_kind="未知", retriable=False)


def _retry_delay_seconds(error: LLMRequestError, attempt: int) -> float:
    """优先遵守服务端 Retry-After；没有时使用 1 秒、2 秒退避。"""

    if error.retry_after_seconds is not None:
        return error.retry_after_seconds
    return _RETRY_DELAY_SECONDS[attempt - 1]


def _extract_chat_content(raw_response: bytes, stage: str) -> str:
    """从 Chat Completions 的 ``choices[0].message.content`` 取出文本。

    参数：第三方接口返回的 UTF-8 JSON 字节和当前步骤名称。
    返回：模型输出的纯文本。
    限制：只接受标准 Chat Completions 的第一条候选答案；空 choices、多模态片段
    或非文本 content 都会明确报错，不能把未知响应当成业务事实。
    """

    try:
        response = json.loads(raw_response.decode("utf-8"))
        choices = response["choices"]
        content = choices[0]["message"]["content"]
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
        raise LLMProcessingError(stage, "第三方接口响应不含标准 Chat Completions 文本") from exc
    if not isinstance(content, str) or not content.strip():
        raise LLMProcessingError(stage, "第三方接口返回了空的或非文本模型内容")
    return content


def _parse_json_object(content: str, stage: str) -> dict[str, Any]:
    """解析模型文本中的单个 JSON 对象，并容忍常见的输出包装。

    参数：模型回复文本和当前步骤名称。
    返回：待交给 Pydantic 验证的字典。
    限制：只接受唯一的 JSON 对象；数组、截断 JSON、多个 JSON 对象和非 JSON
    返回都被视为技术失败。若模型在唯一对象前后多写了说明文字或 Markdown
    围栏，只提取该对象，随后仍必须通过 Pydantic 数据结构校验。
    """

    cleaned = _unwrap_json_fence(content.strip())
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        value = _extract_single_embedded_json_object(cleaned, stage, exc)
    if not isinstance(value, dict):
        raise LLMProcessingError(stage, "模型返回的 JSON 顶层不是对象")
    return value


def _unwrap_json_fence(content: str) -> str:
    """剥离完整或正文中唯一的 Markdown JSON 围栏，不改写围栏内的字符。"""

    if content.startswith("```") and content.endswith("```"):
        lines = content.splitlines()
        if len(lines) >= 2:
            return "\n".join(lines[1:-1]).strip()
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", content, flags=re.DOTALL)
    return fenced[0].strip() if len(fenced) == 1 else content


def _extract_single_embedded_json_object(
    content: str,
    stage: str,
    original_error: json.JSONDecodeError,
) -> dict[str, Any]:
    """从前后夹有说明文字的回复中提取唯一顶层 JSON 对象。

    此处不修补 JSON，也不从自然语言推断字段，只接受 ``JSONDecoder`` 已成功
    解析出的对象。多个并列对象无法确定哪一个是正式答案，因此仍安全失败。
    """

    decoder = json.JSONDecoder()
    candidates: list[tuple[int, int, object]] = []
    for start, character in enumerate(content):
        if character != "{":
            continue
        try:
            value, end = decoder.raw_decode(content[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            candidates.append((start, start + end, value))
    top_level = [
        candidate
        for candidate in candidates
        if not any(
            other_start < candidate[0] and candidate[1] <= other_end
            for other_start, other_end, _ in candidates
        )
    ]
    if not top_level:
        raise LLMProcessingError(stage, "模型未返回可解析的 JSON 对象") from original_error
    if len(top_level) != 1:
        raise LLMProcessingError(stage, "模型未返回唯一且可解析的 JSON 对象") from original_error
    value = top_level[0][2]
    assert isinstance(value, dict)
    return value


def _non_negative_int(value: object) -> int | None:
    """只接受第三方响应中的非负整数Token计数。"""

    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _safe_error(exc: Exception) -> str:
    """把异常压缩为可展示文本，避免泄露密钥、原文或过长调试信息。"""

    name = type(exc).__name__
    message = str(exc).replace("\n", " ").strip()
    # 公开理由只需要定位失败类型；保留全部异常文本既难读也可能携带敏感上下文。
    if len(message) > 240:
        message = message[:237] + "..."
    return f"{name}: {message}" if message else name
