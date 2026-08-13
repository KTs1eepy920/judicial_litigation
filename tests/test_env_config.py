from __future__ import annotations

from pathlib import Path

import pytest

from judicial_litigation.llm import (
    API_BASE_URL_ENV,
    API_KEY_ENV,
    MODEL_ENV,
    TIMEOUT_ENV,
    _configured_timeout,
    load_env_file,
)


def test_env_file_loads_only_model_settings_and_preserves_terminal_values(
    tmp_path: Path,
):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# 注释",
                'LLM_TOKEN_API_KEY="file-secret"',
                "LLM_TOKEN_API_BASE_URL=https://example.test/v1",
                "export LLM_TOKEN_MODEL=file-model",
                "LLM_TOKEN_TIMEOUT_SECONDS='180'",
                "UNRELATED_SETTING=ignored",
            ]
        ),
        encoding="utf-8",
    )
    target = {MODEL_ENV: "terminal-model"}

    load_env_file(env_file, target)

    assert target[API_KEY_ENV] == "file-secret"
    assert target[API_BASE_URL_ENV] == "https://example.test/v1"
    assert target[MODEL_ENV] == "terminal-model"
    assert target[TIMEOUT_ENV] == "180"
    assert "UNRELATED_SETTING" not in target


def test_env_file_reports_malformed_line(tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_TOKEN_MODEL\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="第1行格式错误"):
        load_env_file(env_file, {})


@pytest.mark.parametrize("value", ["abc", "0", "-1"])
def test_timeout_setting_must_be_positive_number(monkeypatch, value: str):
    monkeypatch.setenv(TIMEOUT_ENV, value)

    with pytest.raises(RuntimeError, match="必须"):
        _configured_timeout()
