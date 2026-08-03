#!/usr/bin/env python3
"""运行 AlphaMining 对齐的 AlphaAgent 因子挖掘（搜索资产不含 test）。"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None  # type: ignore[assignment]

from alphaagent.data.panel import load_panel  # noqa: E402
from alphaagent.experiment import (  # noqa: E402
    DEFAULT_ALIGNED_CONFIG,
    assert_search_panel_is_test_free,
    load_aligned_protocol,
)
from alphaagent.experiment.alphamining import resolve_repo_path  # noqa: E402
from alphaagent.factor import init_library  # noqa: E402
from alphaagent.factor.mining import MiningConfig  # noqa: E402
from alphaagent.factor.mining.context import StockEvalContext  # noqa: E402
from alphaagent.factor.qlib_export import portable_prompt_instructions  # noqa: E402


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_ALIGNED_CONFIG))
    parser.add_argument("--check-only", action="store_true", help="只校验 panel/因子库边界，不调用 LLM")
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--user-message",
        default=(
            "请围绕 OHLCV+VWAP 提出多个机制不同、可由 Qlib 重放的日频因子。"
            "主要在 train 迭代，只用少量 valid 检查；达到 AlphaMining train+pooled 门槛后提交。"
        ),
    )
    return parser.parse_args()


def main() -> int:
    if load_dotenv is not None:
        load_dotenv(ROOT / ".env")
    args = _args()
    protocol = load_aligned_protocol(args.config)
    data, segments, mining = protocol["data"], protocol["segments"], protocol["mining"]
    panel_path = resolve_repo_path(data["panel_path"])
    panel = load_panel(panel_path)
    assert_search_panel_is_test_free(panel, protocol)

    factorlib_path = resolve_repo_path(mining["factorlib_path"])
    if not (factorlib_path / "manifest.json").is_file():
        init_library(
            factorlib_path,
            panel=panel,
            panel_path=panel_path,
            n_sample_rows=min(200_000, len(panel)),
            max_factors=int(mining["max_factors"]),
            sample_seed=42,
        )
        print(f"已初始化对齐因子库: {factorlib_path}")

    dates = panel.index.get_level_values("datetime")
    print(
        f"协议校验通过: {protocol['protocol_version']} | panel={panel.shape} | "
        f"max_date={dates.max().date()} | test_rows=0"
    )
    if args.check_only:
        return 0

    api_key = os.environ.get("OPENAI_API_KEY")
    model = os.environ.get("MODEL")
    if not api_key or not model:
        raise SystemExit("请在 .env 设置 OPENAI_API_KEY 与 MODEL")

    # check-only 不应要求安装 AgentScope；只在真正启动 LLM 时导入。
    from alphaagent.factor.mining.agentscope_run import run_factor_mining_agentscope

    config = MiningConfig(
        eval=StockEvalContext(
            panel_path=panel_path,
            train_start=str(segments["train"][0]),
            train_end=str(segments["train"][1]),
            val_start=str(segments["valid"][0]),
            val_end=str(segments["valid"][1]),
            label_col=data.get("label_col", protocol["target"]["name"]),
            history_start=str(data["history_start"]),
            include_fundamentals=False,
        ),
        model=model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_turns=args.max_turns or int(mining["max_turns"]),
        max_tool_calls_per_round=int(mining["max_tool_calls_per_round"]),
        max_tool_workers=int(mining["max_tool_workers"]),
        max_parallel_eval=int(mining["max_parallel_eval"]),
        factorlib_path=factorlib_path,
        max_cs_corr=float(protocol["admission"]["exposure_corr_max"]),
        registry_path=resolve_repo_path(mining["registry_path"]),
        expr_dir=resolve_repo_path(mining["expression_dir"]),
        admission_profile="alphamining",
        admission_thresholds=dict(protocol["admission"]),
        protocol_version=protocol["protocol_version"],
    )
    result = asyncio.run(
        run_factor_mining_agentscope(
            config,
            args.user_message,
            api_key=api_key,
            base_url=os.environ.get("OPENAI_API_BASE"),
            log_dir=resolve_repo_path(mining["log_dir"]),
            include_operator_catalog=False,
            extra_instructions=portable_prompt_instructions(protocol),
            verbose=not args.quiet,
        )
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
