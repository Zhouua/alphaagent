#!/usr/bin/env python3
"""从 Qlib cn_data 生成 AlphaAgent 搜索 panel（仅 history/train/valid）。"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alphaagent.data.qlib_panel import build_and_save_aligned_mining_panel  # noqa: E402
from alphaagent.experiment import DEFAULT_ALIGNED_CONFIG, load_aligned_protocol  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_ALIGNED_CONFIG))
    parser.add_argument(
        "--provider-uri",
        default=os.environ.get("QLIB_PROVIDER_URI"),
        help="覆盖 YAML；默认先读 QLIB_PROVIDER_URI，再读配置",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument("--kernels", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()

    config = load_aligned_protocol(args.config)
    out, panel = build_and_save_aligned_mining_panel(
        config,
        provider_uri=args.provider_uri,
        output=args.output,
        kernels=args.kernels,
    )
    dates = panel.index.get_level_values("datetime")
    instruments = panel.index.get_level_values("instrument")
    print(f"已写入 test-free mining panel: {out}")
    print(
        f"shape={panel.shape} instruments={instruments.nunique()} "
        f"dates={dates.min().date()}..{dates.max().date()}"
    )
    print("test rows=0；2022-01-01 之后的数据未写入搜索资产")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
