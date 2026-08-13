from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.run_evaluation import (
    CaseRunSummary,
    CaseRecordWriter,
    RecordingHTTPPost,
    _analyze_chat_response,
    _print_evaluation_summary,
    evaluate_file,
)
from judicial_litigation.pipeline import JudicialLitigationPipeline


def _sample(sample_id: str, body: str) -> dict[str, object]:
    return {
        "id": sample_id,
        "标题": "测试公告",
        "正文": body,
        "主体": "甲公司",
        "事件标签": "司法诉讼",
        "主体类型": "产业公司",
        "股东背景": "国有企业",
        "人工标准答案": {"案件事实": [], "重要性等级": "3"},
    }


def _write_dataset(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def _steps(record: dict[str, object]) -> list[str]:
    entries = record["执行记录"]
    assert isinstance(entries, list)
    return [entry["步骤"] for entry in entries if isinstance(entry, dict)]


def test_evaluation_writes_one_fact_file_per_article_without_old_outputs(
    tmp_path: Path, helpers, capsys
):
    body = "甲公司作为被告涉及合同纠纷。"
    dataset = tmp_path / "samples.jsonl"
    _write_dataset(dataset, [_sample("J001", body)])
    output_dir = tmp_path / "evaluation"
    pipeline = JudicialLitigationPipeline(backend=helpers["make_backend"](body, ["passive"]))

    paths = evaluate_file(
        dataset,
        output_dir,
        model="fake-model",
        pipeline=pipeline,
        show_progress=True,
    )

    assert paths == [output_dir / "J001.json"]
    record = json.loads(paths[0].read_text(encoding="utf-8"))
    assert record["记录格式"] == "逐步事实记录-v1"
    assert record["案例id"] == "J001"
    assert record["输入"]["正文"] == body
    assert record["人工对照"]["是否一致"] is True
    assert record["运行结束"]["Token用量"]["统计状态"] == "后端不支持"
    assert _steps(record) == [
        "输入已读取",
        "第一步案件、主体与角色确认：模型结构化结果",
        "第一步案件、主体与角色确认：证据核验",
        "被告确认后的直接定级",
        "最终返回",
    ]
    term_check = record["执行记录"][2]
    assert term_check["逐项事实"][0]["实际处理"] == "保留"
    assert term_check["逐项事实"][0]["核验前"] == term_check["逐项事实"][0]["核验后"]
    assert "金额" not in "\n".join(_steps(record))
    assert "Z3" not in "\n".join(_steps(record))
    assert not (output_dir / "report.json").exists()
    assert not (output_dir / "run.jsonl").exists()
    assert not (output_dir / "traces").exists()
    terminal_output = capsys.readouterr().out
    assert "[1/1] J001 | 完成 | 预测3 | 人工3 | 正确" in terminal_output
    assert "完成：1条 | 需人工：0条 | 技术失败：0条" in terminal_output
    assert "正确：1条 | 准确率：100.0%" in terminal_output
    assert "运行成功率：100.0%" in terminal_output
    assert "总Token：不可用" in terminal_output
    assert f"结果目录：{output_dir}" in terminal_output


def test_only_executed_steps_are_written_after_first_model_step_fails(tmp_path: Path, helpers):
    dataset = tmp_path / "samples.jsonl"
    _write_dataset(dataset, [_sample("J004", "甲公司涉及合同纠纷。")])
    output_dir = tmp_path / "failed"
    pipeline = JudicialLitigationPipeline(backend=helpers["FailingBackend"]())

    paths = evaluate_file(
        dataset,
        output_dir,
        model="fake-model",
        pipeline=pipeline,
        show_progress=False,
    )

    record = json.loads(paths[0].read_text(encoding="utf-8"))
    steps = _steps(record)
    assert steps == ["输入已读取", "流水线技术异常", "流水线问题分类", "最终返回"]
    assert all("第二步角色" not in step for step in steps)
    assert all("金额处理" not in step for step in steps)
    assert "TimeoutError" in record["执行记录"][1]["实际异常"]


def test_technical_failure_is_visible_in_terminal(tmp_path: Path, helpers, capsys):
    dataset = tmp_path / "samples.jsonl"
    _write_dataset(dataset, [_sample("J004", "甲公司涉及合同纠纷。")])
    output_dir = tmp_path / "failed"
    pipeline = JudicialLitigationPipeline(backend=helpers["FailingBackend"]())

    evaluate_file(
        dataset,
        output_dir,
        model="fake-model",
        pipeline=pipeline,
        show_progress=True,
    )

    terminal_output = capsys.readouterr().out
    assert (
        "[1/1] J004 | 技术失败 | 预测需人工确认 | 人工3 | 未判断"
        in terminal_output
    )
    assert "完成：0条 | 需人工：0条 | 技术失败：1条" in terminal_output
    assert "正确：0条 | 准确率：0.0%" in terminal_output
    assert "运行成功率：0.0%" in terminal_output


def test_summary_marks_token_total_as_partial_when_some_usage_is_missing(
    tmp_path: Path,
    capsys,
):
    summaries = [
        CaseRunSummary(
            sample_id="J001",
            status="完成",
            predicted_level="3",
            gold_level="3",
            is_correct=True,
            elapsed_seconds=1.0,
            usage={"统计状态": "完整", "总Token数": 100},
        ),
        CaseRunSummary(
            sample_id="J004",
            status="技术失败",
            predicted_level=None,
            gold_level="3",
            is_correct=None,
            elapsed_seconds=2.0,
            usage={"统计状态": "未返回", "总Token数": 0},
        ),
    ]

    _print_evaluation_summary(summaries, elapsed_seconds=3.0, output_dir=tmp_path)

    terminal_output = capsys.readouterr().out
    assert "正确：1条 | 准确率：50.0%" in terminal_output
    assert "运行成功率：50.0%" in terminal_output
    assert "总Token：100（部分请求未返回）" in terminal_output


def test_http_recorder_keeps_exact_body_and_response_without_auth_header(tmp_path: Path):
    output = tmp_path / "J001.json"
    writer = CaseRecordWriter(output, {"执行记录": []})
    seen_headers: dict[str, str] = {}

    def fake_http(_url, headers, _body, _timeout):
        seen_headers.update(headers)
        return b'{"choices":[{"message":{"content":"{}"}}]}'

    recorder = RecordingHTTPPost(fake_http, writer)
    response = recorder(
        "https://offline.test/v1/chat/completions",
        {"Authorization": "Bearer secret", "Content-Type": "application/json"},
        b'{"model":"fake-model"}',
        12.0,
    )

    record = json.loads(output.read_text(encoding="utf-8"))
    event = record["执行记录"][0]
    assert response == b'{"choices":[{"message":{"content":"{}"}}]}'
    assert seen_headers["Authorization"] == "Bearer secret"
    assert event["实际请求体"]["UTF8原文"] == '{"model":"fake-model"}'
    assert event["实际HTTP响应"]["UTF8原文"] == response.decode("utf-8")
    assert "Authorization" not in json.dumps(record, ensure_ascii=False)
    assert "secret" not in json.dumps(record, ensure_ascii=False)


def test_json_parse_fact_shows_each_top_level_candidate():
    raw_response = json.dumps(
        {"choices": [{"message": {"content": '说明 {"a": 1} 还有 {"b": 2}'}}]},
        ensure_ascii=False,
    )

    facts = _analyze_chat_response(raw_response, "第一步术语识别")

    assert facts["核心解析结论"] == "模型未返回唯一且可解析的 JSON 对象"
    assert facts["顶层对象候选数量"] == 2
    assert [item["对象原文"] for item in facts["可解析JSON对象候选"]] == [
        '{"a": 1}',
        '{"b": 2}',
    ]


def test_nonempty_output_directory_is_never_overwritten(tmp_path: Path):
    dataset = tmp_path / "samples.jsonl"
    _write_dataset(dataset, [_sample("J001", "甲公司涉及合同纠纷。")])
    output_dir = tmp_path / "existing"
    output_dir.mkdir()
    old_file = output_dir / "J001.json"
    old_file.write_text("旧记录", encoding="utf-8")

    with pytest.raises(FileExistsError, match="不是空目录"):
        evaluate_file(dataset, output_dir, model="fake-model", pipeline=object())
    assert old_file.read_text(encoding="utf-8") == "旧记录"
