#!/usr/bin/env python3
"""用 AlphaMining 的固定公共评估器比较 AlphaAgent/AlphaMining 因子库。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alphaagent.experiment import (  # noqa: E402
    DEFAULT_ALIGNED_CONFIG,
    load_aligned_protocol,
    protocol_snapshot,
)
from alphaagent.experiment.alphamining import resolve_repo_path  # noqa: E402
from alphaagent.experiment.comparison import compare_public_reports  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_ALIGNED_CONFIG))
    parser.add_argument("--alphamining-repo", required=True, type=Path)
    parser.add_argument("--alphaagent-registry", default=None)
    parser.add_argument("--alphamining-registry", default=None)
    parser.add_argument("--segment", choices=("valid", "test"), default="valid")
    parser.add_argument(
        "--public-test",
        action="store_true",
        help="显式授权最终 held-out test；搜索/调参阶段禁止传入",
    )
    parser.add_argument("--python", default=sys.executable, help="能运行 AlphaMining 的 Python 解释器")
    parser.add_argument("--output-dir", default=None)
    return parser


def _assert_test_authorized(parser: argparse.ArgumentParser, segment: str, public_test: bool) -> None:
    if segment == "test" and not public_test:
        parser.error("test 是 held-out；最终冻结因子库后才可用 --segment test --public-test")


def _alphamining_snapshot(python: str, repo: Path, env: dict[str, str]) -> dict:
    code = """import json
from mining import config
print(json.dumps({
  'segments': config.SEGMENTS,
  'label': config.LABEL_FIELD,
  'label_expr': config.LABEL_EXPR,
  'pool': config.BACKTEST_POOL,
  'benchmark': config.BACKTEST_BENCHMARK,
  'ridge': config.RIDGE_CONFIG['kwargs'],
  'topk': config.BACKTEST_TOPK,
  'n_drop': config.BACKTEST_NDROP,
  'open_cost': config.BACKTEST_COST_OPEN,
  'close_cost': config.BACKTEST_COST_CLOSE,
  'min_cost': config.BACKTEST_MIN_COST,
  'account': config.BACKTEST_ACCOUNT,
}))"""
    proc = subprocess.run(
        [python, "-c", code],
        cwd=repo,
        env=env,
        check=True,
        text=True,
        capture_output=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _assert_alphamining_protocol(snapshot: dict, protocol: dict) -> None:
    wanted = {
        "segments": {k: [str(v[0]), str(v[1])] for k, v in protocol["segments"].items()},
        "label": "open",
        "label_expr": protocol["target"]["expression"],
        "pool": protocol["data"]["universe"],
        "benchmark": protocol["data"]["benchmark"],
        "ridge": {
            "estimator": protocol["model"]["estimator"],
            "alpha": protocol["model"]["alpha"],
            "fit_intercept": protocol["model"]["fit_intercept"],
        },
        "topk": protocol["strategy"]["topk"],
        "n_drop": protocol["strategy"]["n_drop"],
        "open_cost": protocol["strategy"]["open_cost"],
        "close_cost": protocol["strategy"]["close_cost"],
        "min_cost": protocol["strategy"]["min_cost"],
        "account": protocol["strategy"]["account"],
    }
    diffs = [f"{key}: AlphaMining={snapshot.get(key)!r}, protocol={value!r}" for key, value in wanted.items() if snapshot.get(key) != value]
    if diffs:
        raise SystemExit("AlphaMining 配置未对齐，拒绝评估:\n" + "\n".join(diffs))


def _verify_frozen_alphaagent_export(registry: Path, protocol: dict) -> None:
    manifest_path = resolve_repo_path(protocol["export"]["manifest_path"])
    if not manifest_path.is_file():
        raise SystemExit(f"public test 要求先冻结导出 manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(registry.read_bytes()).hexdigest()
    if digest != manifest.get("registry_sha256"):
        raise SystemExit("AlphaAgent registry 在导出后发生变化；请重新导出并冻结，再运行 public test")
    if manifest.get("contains_test_metrics") is not False:
        raise SystemExit("导出 manifest 未声明 contains_test_metrics=false，拒绝 public test")
    if manifest.get("search_data_max") != str(protocol["data"]["mining_end"]):
        raise SystemExit("导出 manifest 的搜索数据边界不等于 valid end，拒绝 public test")
    if manifest.get("protocol") != protocol_snapshot(protocol):
        raise SystemExit("导出 manifest 的协议快照与当前协议不一致，拒绝 public test")


def _run_one(
    python: str,
    repo: Path,
    registry: Path,
    segment: str,
    out_dir: Path,
    env: dict[str, str],
) -> Path:
    cli_args = [
        "scripts/run_backtest.py",
        "--methods",
        "alphamining",
        "--registry",
        str(registry),
        "--segment",
        segment,
        "--out-dir",
        str(out_dir),
    ]
    if segment == "valid":
        # AlphaMining 的默认 handler 为了复用会加载到 test end。valid 运行时在
        # 子进程内临时把 handler 上限压到 valid end，不改动 AlphaMining 仓库。
        code = (
            "import runpy,sys; from mining import config; "
            "config.SEGMENTS=dict(config.SEGMENTS); "
            "config.SEGMENTS['test']=config.SEGMENTS['valid']; "
            f"sys.argv={cli_args!r}; "
            "runpy.run_path('scripts/run_backtest.py',run_name='__main__')"
        )
        command = [python, "-c", code]
    else:
        command = [python, *cli_args]
    subprocess.run(command, cwd=repo, env=env, check=True)
    report = out_dir / "alphamining.json"
    if not report.is_file():
        raise FileNotFoundError(f"公共评估器未生成报告: {report}")
    return report


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    _assert_test_authorized(parser, args.segment, args.public_test)
    protocol = load_aligned_protocol(args.config)
    repo = args.alphamining_repo.expanduser().resolve()
    if not (repo / "scripts/run_backtest.py").is_file():
        parser.error(f"无 AlphaMining 公共评估入口: {repo / 'scripts/run_backtest.py'}")
    aa_registry = resolve_repo_path(args.alphaagent_registry or protocol["export"]["registry_path"])
    am_registry = (Path(args.alphamining_registry).expanduser().resolve() if args.alphamining_registry else repo / "factors/registry.json")
    for name, path in (("AlphaAgent", aa_registry), ("AlphaMining", am_registry)):
        if not path.is_file():
            parser.error(f"{name} registry 不存在: {path}")
    if args.segment == "test":
        _verify_frozen_alphaagent_export(aa_registry, protocol)

    output = resolve_repo_path(args.output_dir or f"artifacts/experiments/alphamining_aligned/public_{args.segment}")
    raw = output / "raw"
    env = os.environ.copy()
    env.setdefault("QLIB_PROVIDER_URI", str(Path(protocol["data"]["provider_uri"]).expanduser()))
    env.setdefault("MPLCONFIGDIR", "/tmp/alphaagent-matplotlib")
    snapshot = _alphamining_snapshot(args.python, repo, env)
    _assert_alphamining_protocol(snapshot, protocol)

    am_report = _run_one(args.python, repo, am_registry, args.segment, raw / "alphamining", env)
    aa_report = _run_one(args.python, repo, aa_registry, args.segment, raw / "alphaagent", env)
    compare_public_reports(
        [("AlphaMining", am_report), ("AlphaAgent", aa_report)],
        output,
    )
    print(f"公共对比完成: {output}")
    print(f"segment={args.segment}; test_authorized={bool(args.public_test)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
