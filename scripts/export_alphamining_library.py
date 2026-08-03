#!/usr/bin/env python3
"""将对齐 FactorZoo 导出为 AlphaMining-compatible registry。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alphaagent.experiment import DEFAULT_ALIGNED_CONFIG, load_aligned_protocol  # noqa: E402
from alphaagent.factor.qlib_export import export_alphamining_registry  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_ALIGNED_CONFIG))
    parser.add_argument("--lib", default=None, help="默认读取配置 mining.factorlib_path")
    parser.add_argument("--output", default=None)
    parser.add_argument("--manifest", default=None)
    parser.add_argument(
        "--skip-incompatible",
        action="store_true",
        help="跳过旧式非公共字段/算子；默认遇到一个不兼容因子即失败",
    )
    args = parser.parse_args()
    config = load_aligned_protocol(args.config)
    result = export_alphamining_registry(
        args.lib or config["mining"]["factorlib_path"],
        config,
        output=args.output,
        manifest_path=args.manifest,
        skip_incompatible=args.skip_incompatible,
    )
    print(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in result.items()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
