"""从 Qlib cn_data 构建严格 test-free 的 AlphaMining 对齐搜索 panel。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from alphaagent.data.panel import save_panel
from alphaagent.experiment.alphamining import (
    assert_search_panel_is_test_free,
    resolve_repo_path,
)


def _canonical_index(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame.index, pd.MultiIndex):
        raise ValueError("Qlib D.features 返回值不是 MultiIndex")
    names = list(frame.index.names)
    if "datetime" not in names or "instrument" not in names:
        raise ValueError(f"Qlib panel 索引缺少 datetime/instrument: {names}")
    if names != ["datetime", "instrument"]:
        frame = frame.reorder_levels(["datetime", "instrument"])
    dt = pd.to_datetime(frame.index.get_level_values("datetime"))
    inst = frame.index.get_level_values("instrument").astype(str)
    frame = frame.copy()
    frame.index = pd.MultiIndex.from_arrays([dt, inst], names=["datetime", "instrument"])
    return frame.sort_index()


def fetch_aligned_mining_panel(
    config: dict[str, Any],
    *,
    provider_uri: str | Path | None = None,
    kernels: int = 8,
) -> pd.DataFrame:
    """只读取 history/train/valid；绝不请求 test 区间。"""
    try:
        import qlib
        from qlib.constant import REG_CN
        from qlib.data import D
    except ImportError as exc:  # pragma: no cover - 依赖错误在服务器上直观呈现
        raise RuntimeError("缺少 pyqlib；请安装项目的 qlib extra: pip install -e '.[qlib]'") from exc

    data = config["data"]
    target = config["target"]
    uri = Path(provider_uri or data["provider_uri"]).expanduser()
    if not uri.exists():
        raise FileNotFoundError(f"Qlib provider 不存在: {uri}")
    if str(data.get("region", "cn")).lower() != "cn":
        raise ValueError("对齐协议只允许 Qlib REG_CN")

    qlib.init(provider_uri=str(uri), region=REG_CN, kernels=max(1, int(kernels)))
    fields = [f"${name}" for name in data["fields"]]
    qlib_fields = [*fields, target["expression"]]
    names = [*data["fields"], target["name"]]
    # end_time 固定为 valid end。Ref 的前瞻窗口最多访问 2021-12 embargo，
    # 不会触及 2022-01-01 开始的 test。
    # D.features 不接受裸字符串；D.instruments 保留 csi300 的 PIT 成分区间。
    instruments = D.instruments(data["universe"])
    frame = D.features(
        instruments=instruments,
        fields=qlib_fields,
        start_time=data["history_start"],
        end_time=data["mining_end"],
        freq="day",
    )
    if frame.empty:
        raise ValueError("Qlib 返回空 panel；请检查 provider_uri 与 csi300 instruments 文件")
    if frame.shape[1] != len(names):
        raise ValueError(f"Qlib 返回 {frame.shape[1]} 列，协议要求 {len(names)} 列")
    frame = frame.copy()
    frame.columns = names
    frame = _canonical_index(frame)
    frame = frame[~frame.index.duplicated(keep="last")]
    for name in names:
        frame[name] = pd.to_numeric(frame[name], errors="coerce").astype("float32")
    assert_search_panel_is_test_free(frame, config)
    return frame


def build_and_save_aligned_mining_panel(
    config: dict[str, Any],
    *,
    provider_uri: str | Path | None = None,
    output: str | Path | None = None,
    kernels: int = 8,
) -> tuple[Path, pd.DataFrame]:
    panel = fetch_aligned_mining_panel(config, provider_uri=provider_uri, kernels=kernels)
    out = resolve_repo_path(output or config["data"]["panel_path"])
    save_panel(panel, out)
    return out, panel
