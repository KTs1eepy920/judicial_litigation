"""单条舆情的运行入口。

用户可提供一个 JSON 文件，也可把 JSON 通过标准输入传入。命令行只打印公开的
四字段结果；完整术语、谓词、金额和 Z3 轨迹必须显式通过 ``--debug-output``
 写入另一个文件，避免调试信息混入业务输出。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from pydantic import ValidationError

from judicial_litigation.llm import (
    DEFAULT_API_BASE_URL,
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT_SECONDS,
    LLMTokenBackend,
)
from judicial_litigation.models import NewsInput
from judicial_litigation.pipeline import JudicialLitigationPipeline


def build_parser() -> argparse.ArgumentParser:
    """声明命令行参数，不执行模型调用。

    返回：配置完成的 ``ArgumentParser``。
    限制：``--model`` 与 ``--api-base-url`` 只改变第三方调用配置，不会绕过输入
    校验或规则核验。密钥不提供命令行参数，以免出现在终端历史中。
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


def main(argv: list[str] | None = None) -> int:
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


def _read_json(path: str | None) -> object:
    """从指定 UTF-8 文件或标准输入读取一条 JSON 值。

    限制：这里只负责读取和 JSON 反序列化；字段语义由 ``NewsInput`` 校验。
    """

    if path:
        return json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    return json.load(sys.stdin)


if __name__ == "__main__":
    raise SystemExit(main())
