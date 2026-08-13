from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from experiments.run_ab_evaluation import (
    DirectEvidence,
    DirectPromptResponse,
    DirectPromptRunner,
    _direct_evidence_issues,
    evaluate_ab_file,
)
from judicial_litigation.llm import LLMTokenBackend, TokenUsageSnapshot
from judicial_litigation.models import EvidenceSource, FinalOutput, ImportanceValue, NewsInput


@dataclass
class _Trace:
    technical_error: str | None = None
    evidence_issues: list[str] = field(default_factory=list)

    def model_dump(self, **_kwargs):
        return {
            "technical_error": self.technical_error,
            "evidence_issues": self.evidence_issues,
        }


@dataclass
class _PipelineResult:
    final: FinalOutput
    trace: _Trace


class _RoutingPipeline:
    """不调用网络的 A 替身，模拟两次模型请求及已有流水线的最终输出。"""

    def __init__(self, outputs: dict[str, FinalOutput]):
        self.outputs = outputs
        self.received: list[NewsInput] = []
        self.request_count = 0
        self.reported_request_count = 0
        self.total_tokens = 0

    def usage_snapshot(self) -> TokenUsageSnapshot:
        return TokenUsageSnapshot(
            request_count=self.request_count,
            reported_request_count=self.reported_request_count,
            prompt_tokens=self.total_tokens // 2,
            completion_tokens=self.total_tokens // 2,
            total_tokens=self.total_tokens,
        )

    def run(self, news: NewsInput) -> _PipelineResult:
        self.received.append(news)
        self.request_count += 2
        self.reported_request_count += 2
        self.total_tokens += 100
        return _PipelineResult(final=self.outputs[news.subject], trace=_Trace())


class _RoutingDirectRunner:
    """不调用网络的 B 替身；其 run 方法只接收原始 NewsInput。"""

    def __init__(self, outputs: dict[str, DirectPromptResponse]):
        self.outputs = outputs
        self.received: list[NewsInput] = []
        self.request_count = 0
        self.reported_request_count = 0
        self.total_tokens = 0

    def usage_snapshot(self) -> TokenUsageSnapshot:
        return TokenUsageSnapshot(
            request_count=self.request_count,
            reported_request_count=self.reported_request_count,
            prompt_tokens=self.total_tokens // 2,
            completion_tokens=self.total_tokens // 2,
            total_tokens=self.total_tokens,
        )

    def run(self, news: NewsInput) -> DirectPromptResponse:
        self.received.append(news)
        self.request_count += 1
        self.reported_request_count += 1
        self.total_tokens += 40
        return self.outputs[news.subject]


def _final(subject: str, level: ImportanceValue) -> FinalOutput:
    return FinalOutput(
        事件标签="司法诉讼",
        重要性等级=level,
        舆情摘要=f"{subject}涉及合同纠纷。",
        判断理由=f"{subject}的测试理由。",
    )


def _direct(subject: str, level: ImportanceValue, quote: str) -> DirectPromptResponse:
    return DirectPromptResponse(
        最终判定=_final(subject, level),
        原文证据=[DirectEvidence(原文=quote, 来源=EvidenceSource.BODY, 用途="角色依据")],
    )


def _write_dataset(path: Path) -> None:
    rows = [
        {
            "id": "J001",
            "标题": "测试公告",
            "正文": "甲公司作为被告涉及合同纠纷。",
            "主体": "甲公司",
            "事件标签": "司法诉讼",
            "主体类型": "产业公司",
            "股东背景": "国有企业",
            "人工标准答案": {"案件事实": [], "重要性等级": "3"},
        },
        {
            "id": "J002",
            "标题": "测试公告",
            "正文": "乙公司作为原告涉及合同纠纷。",
            "主体": "乙公司",
            "事件标签": "司法诉讼",
            "主体类型": "产业公司",
            "股东背景": "国有企业",
            "人工标准答案": {"案件事实": [], "重要性等级": "2"},
        },
    ]
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_ab_report_keeps_both_final_outputs_to_the_same_four_fields(tmp_path: Path):
    dataset = tmp_path / "samples.jsonl"
    _write_dataset(dataset)
    pipeline = _RoutingPipeline(
        {
            "甲公司": _final("甲公司", ImportanceValue.LEVEL_3),
            "乙公司": _final("乙公司", ImportanceValue.LEVEL_2),
        }
    )
    direct_runner = _RoutingDirectRunner(
        {
            "甲公司": _direct("甲公司", ImportanceValue.LEVEL_3, "甲公司作为被告"),
            "乙公司": _direct("乙公司", ImportanceValue.LEVEL_3, "模型虚构的证据"),
        }
    )

    output_dir = tmp_path / "ab_output"
    report = evaluate_ab_file(
        dataset,
        output_dir,
        model="fake-model",
        pipeline=pipeline,
        direct_runner=direct_runner,
        show_progress=False,
    )

    assert report["接口预检"]["状态"] == "未执行"
    first = report["案例对比"][0]
    expected_fields = {"事件标签", "重要性等级", "舆情摘要", "判断理由"}
    assert set(first["当前项目输出"]) == expected_fields
    assert set(first["直接Prompt输出"]) == expected_fields
    assert report["汇总对比"]["当前项目"]["严格准确率"] == 1.0
    assert report["汇总对比"]["直接Prompt"]["严格准确率"] == 0.5
    assert report["汇总对比"]["当前项目"]["案例API调用次数"] == 4
    assert report["汇总对比"]["直接Prompt"]["案例API调用次数"] == 2
    assert report["汇总对比"]["直接Prompt"]["证据有问题的案例数"] == 1
    assert all(type(item) is NewsInput for item in pipeline.received)
    assert all(type(item) is NewsInput for item in direct_runner.received)
    assert (output_dir / "report.json").is_file()
    assert (output_dir / "traces" / "J001_current_project.json").is_file()
    assert (output_dir / "traces" / "J001_direct_prompt.json").is_file()


def test_direct_prompt_runner_makes_one_request_and_returns_the_public_contract():
    requests: list[dict[str, object]] = []

    def fake_http(_url, _headers, body, _timeout):
        requests.append(json.loads(body.decode("utf-8")))
        payload = {
            "最终判定": {
                "事件标签": "司法诉讼",
                "重要性等级": "3",
                "舆情摘要": "甲公司作为被告涉及合同纠纷。",
                "判断理由": "甲公司作为被告，等级为3。",
            },
            "原文证据": [
                {"原文": "甲公司作为被告", "来源": "body", "用途": "角色依据"}
            ],
        }
        return json.dumps(
            {
                "choices": [{"message": {"content": json.dumps(payload, ensure_ascii=False)}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
            ensure_ascii=False,
        ).encode("utf-8")

    backend = LLMTokenBackend(
        model="fake-model",
        api_base_url="https://offline.test/v1",
        api_key="test-key",
        http_post=fake_http,
    )
    runner = DirectPromptRunner(backend=backend)
    news = NewsInput.model_validate(
        {
            "标题": "测试公告",
            "正文": "甲公司作为被告涉及合同纠纷。",
            "主体": "甲公司",
            "事件标签": "司法诉讼",
            "主体类型": "产业公司",
            "股东背景": "国有企业",
        }
    )

    response = runner.run(news)

    assert response.final_output.model_dump(by_alias=True) == {
        "事件标签": "司法诉讼",
        "重要性等级": "3",
        "舆情摘要": "甲公司作为被告涉及合同纠纷。",
        "判断理由": "甲公司作为被告，等级为3。",
    }
    assert len(requests) == 1
    request = requests[0]
    messages = request["messages"]
    assert isinstance(messages, list)
    assert "术语" not in messages[1]["content"]
    assert "甲公司作为被告涉及合同纠纷。" in messages[1]["content"]
    assert runner.usage_snapshot().request_count == 1


def test_direct_prompt_evaluation_rejects_title_as_decisive_evidence():
    news = NewsInput.model_validate(
        {
            "标题": "甲公司作为被告涉及合同纠纷",
            "正文": "甲公司披露合同纠纷进展。",
            "主体": "甲公司",
            "事件标签": "司法诉讼",
            "主体类型": "金融机构",
            "股东背景": None,
        }
    )
    response = DirectPromptResponse(
        最终判定=_final("甲公司", ImportanceValue.LEVEL_3),
        原文证据=[
            DirectEvidence(
                原文="甲公司作为被告",
                来源=EvidenceSource.TITLE,
                用途="角色依据",
            )
        ],
    )

    issues = _direct_evidence_issues(news, response)

    assert issues == ["第1条决定性证据来自标题，不可用于等级判断"]
