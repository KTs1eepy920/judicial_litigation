"""第三方 LLM Token 调用层的离线验证。

这些测试不读取真实密钥，也不连接火山方舟接口。它们用伪造的 HTTP
响应验证三件事：请求会发到正确的 Chat Completions 地址、不会携带原 OpenAI
专用参数、返回内容必须经过本地 JSON/Pydantic 校验。
"""

from __future__ import annotations

import io
import json
from email.message import Message
from urllib.error import HTTPError

import pytest

import judicial_litigation.llm as llm_module
from judicial_litigation.llm import (
    LLMProcessingError,
    LLMRequestError,
    LLMTokenBackend,
    _parse_json_object,
    _post_json,
)
from judicial_litigation.models import (
    ActiveAmountExtractionResult,
    CaseRoleExtractionResult,
    NewsInput,
    TermExtractionResult,
)
from judicial_litigation.prompts import make_article_id


def _news() -> NewsInput:
    """构造一条最小司法输入，供本文件的离线调用层测试复用。"""

    return NewsInput.model_validate(
        {
            "标题": "甲公司诉讼公告",
            "正文": "甲公司作为被告涉及合同纠纷。",
            "主体": "甲公司",
            "事件标签": "司法诉讼",
            "主体类型": "金融机构",
            "股东背景": None,
        }
    )


def test_llm_token_backend_sends_standard_chat_request_and_parses_locally():
    """验证显式配置、鉴权头和本地结构解析均按第三方约定执行。"""

    observed: dict[str, object] = {}

    def fake_http_post(url: str, headers: dict[str, str], body: bytes, timeout: float) -> bytes:
        # 伪函数代替真实网络：记录请求后返回一个格式正确的最小术语 JSON。
        observed["url"] = url
        observed["headers"] = headers
        observed["payload"] = json.loads(body.decode("utf-8"))
        observed["timeout"] = timeout
        return json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "article_id": "article_000000000000",
                                    "subject_mentions": [],
                                    "cases": [],
                                    "amounts": [],
                                    "other_terms": [],
                                }
                            )
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                },
            }
        ).encode("utf-8")

    news = _news()
    backend = LLMTokenBackend(
        model="offline-test-model",
        api_base_url="https://offline.test/api/v3",
        api_key="only-for-offline-test",
        http_post=fake_http_post,
    )
    result = backend.extract_terms(news)

    payload = observed["payload"]
    assert observed["url"] == "https://offline.test/api/v3/chat/completions"
    assert observed["headers"] == {
        "Authorization": "Bearer only-for-offline-test",
        "Content-Type": "application/json",
    }
    assert payload["model"] == "offline-test-model"
    assert "reasoning" not in payload
    assert "JSON Schema" in payload["messages"][0]["content"]
    # 本地程序生成 article_id，不能相信模型回传的假编号。
    assert result.article_id == make_article_id(news)
    usage = backend.usage_snapshot()
    assert usage.request_count == 1
    assert usage.reported_request_count == 1
    assert usage.prompt_tokens == 100
    assert usage.completion_tokens == 20
    assert usage.total_tokens == 120


@pytest.mark.parametrize(
    "response_model",
    [TermExtractionResult, CaseRoleExtractionResult, ActiveAmountExtractionResult],
)
def test_llm_output_schemas_do_not_request_explanation(response_model):
    schema_text = json.dumps(response_model.model_json_schema(), ensure_ascii=False)

    assert '"explanation"' not in schema_text


def test_llm_token_backend_rejects_non_json_model_content():
    """验证第三方模型不按约定返回 JSON 时，流程会安全转为技术失败。"""

    def fake_http_post(url: str, headers: dict[str, str], body: bytes, timeout: float) -> bytes:
        # Python 的 bytes 字面量只能直接写 ASCII；中文响应先按 UTF-8 编码。
        return '{"choices": [{"message": {"content": "不是JSON"}}]}'.encode("utf-8")

    backend = LLMTokenBackend(api_key="only-for-offline-test", http_post=fake_http_post)
    with pytest.raises(LLMProcessingError, match="模型未返回可解析的 JSON 对象"):
        backend.extract_terms(_news())


def test_json_parser_accepts_one_object_wrapped_in_explanation_text():
    """兼容模型偶发添加的说明文字，但仍只接受唯一 JSON 对象。"""

    payload = _parse_json_object(
        "以下是结果：\n```json\n{\"value\": 1}\n```\n请核对。",
        "离线测试",
    )

    assert payload == {"value": 1}


def test_json_parser_rejects_multiple_top_level_objects():
    """多个对象无法确认哪一个是正式答案，必须安全失败。"""

    with pytest.raises(LLMProcessingError, match="唯一且可解析"):
        _parse_json_object('{"first": 1}\n{"second": 2}', "离线测试")


def test_llm_token_backend_retries_temporary_error_and_writes_safe_logs(monkeypatch):
    """503 会有限重试，日志保留错误码和请求 ID 但绝不包含 Key。"""

    attempts = 0
    sleeps: list[float] = []
    secret = "offline-secret-that-must-not-be-logged"

    def fake_http_post(url: str, headers: dict[str, str], body: bytes, timeout: float) -> bytes:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise LLMRequestError(
                "第三方接口返回 HTTP 503；错误码=ServiceUnavailable；请求ID=req-503",
                error_kind="HTTP",
                http_status=503,
                provider_error_code="ServiceUnavailable",
                request_id="req-503",
                retriable=True,
            )
        return json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "article_id": "article_000000000000",
                                    "subject_mentions": [],
                                    "cases": [],
                                    "amounts": [],
                                    "other_terms": [],
                                }
                            )
                        }
                    }
                ]
            }
        ).encode("utf-8")

    monkeypatch.setattr(llm_module.time, "sleep", sleeps.append)
    backend = LLMTokenBackend(
        api_key=secret,
        http_post=fake_http_post,
    )

    backend.extract_terms(_news())

    assert attempts == 3
    assert sleeps == [1.0, 2.0]
    assert backend.usage_snapshot().request_count == 3
    logs = backend.request_log_snapshot()
    assert len(logs) == 3
    assert logs[0]["HTTP状态码"] == 503
    assert logs[0]["服务端错误码"] == "ServiceUnavailable"
    assert logs[0]["请求ID"] == "req-503"
    assert logs[0]["是否继续重试"] is True
    assert logs[-1]["结果"] == "成功"
    assert secret not in json.dumps(logs, ensure_ascii=False)


def test_llm_token_backend_does_not_retry_forbidden_error(monkeypatch):
    """403 是权限/策略类失败，不重复请求。"""

    attempts = 0

    def fake_http_post(url: str, headers: dict[str, str], body: bytes, timeout: float) -> bytes:
        nonlocal attempts
        attempts += 1
        raise LLMRequestError(
            "第三方接口返回 HTTP 403；错误码=Forbidden；请求ID=req-403",
            error_kind="HTTP",
            http_status=403,
            provider_error_code="Forbidden",
            request_id="req-403",
            retriable=False,
        )

    monkeypatch.setattr(llm_module.time, "sleep", lambda _: pytest.fail("403 不应重试"))
    backend = LLMTokenBackend(api_key="only-for-offline-test", http_post=fake_http_post)

    with pytest.raises(LLMProcessingError, match="HTTP 403"):
        backend.extract_terms(_news())

    assert attempts == 1
    log = backend.request_log_snapshot()[0]
    assert log["HTTP状态码"] == 403
    assert log["是否继续重试"] is False


def test_http_error_log_extracts_only_safe_diagnostic_fields(monkeypatch):
    """错误正文只提取白名单字段，且服务端回显的 Key 会被隐藏。"""

    secret = "offline-secret-that-must-not-be-logged"
    error_body = json.dumps(
        {
            "error": {
                "code": "ModelServerFlowLimitExceeded",
                "message": f"Bearer {secret} is not allowed",
                "request_id": "ark-request-123",
            },
            "untrusted_extra": "这里不会进入日志",
        }
    ).encode("utf-8")
    response_headers = Message()
    response_headers["Retry-After"] = "3"
    http_error = HTTPError(
        "https://offline.test/chat/completions",
        429,
        "Too Many Requests",
        response_headers,
        io.BytesIO(error_body),
    )

    def raise_http_error(*args, **kwargs):
        raise http_error

    monkeypatch.setattr(llm_module, "urlopen", raise_http_error)

    with pytest.raises(LLMRequestError) as captured:
        _post_json(
            "https://offline.test/chat/completions",
            {"Authorization": f"Bearer {secret}", "Content-Type": "application/json"},
            b"{}",
            1,
        )

    error = captured.value
    assert error.http_status == 429
    assert error.provider_error_code == "ModelServerFlowLimitExceeded"
    assert error.request_id == "ark-request-123"
    assert error.retry_after_seconds == 3.0
    assert error.retriable is True
    assert secret not in str(error)
    assert "untrusted_extra" not in str(error)
