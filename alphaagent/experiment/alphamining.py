"""AlphaMining 对齐协议的加载、校验与防泄漏守卫。"""

from __future__ import annotations

from copy import deepcopy
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from alphaagent.core.config import load_yaml
from alphaagent.core.paths import ROOT

DEFAULT_ALIGNED_CONFIG = Path("experiments/alphamining_aligned.yaml")
PROTOCOL_VERSION = "alphamining-aligned-csi300-o2o10-v1"
TARGET_EXPRESSION = "Ref($open, -11) / Ref($open, -1) - 1"
FIELDS = ("open", "high", "low", "close", "volume", "vwap")


class ProtocolError(ValueError):
    """实验配置不满足公共对比协议。"""


def _pair(config: dict[str, Any], section: str) -> tuple[str, str]:
    raw = (config.get("segments") or {}).get(section)
    if not isinstance(raw, list) or len(raw) != 2:
        raise ProtocolError(f"segments.{section} 必须是 [start, end]")
    return str(raw[0]), str(raw[1])


def resolve_repo_path(path: str | Path) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else ROOT / p


def validate_aligned_protocol(config: dict[str, Any]) -> None:
    """拒绝会破坏 AlphaMining 横向可比性的配置漂移。"""
    errors: list[str] = []
    data = config.get("data") or {}
    target = config.get("target") or {}
    model = config.get("model") or {}
    strategy = config.get("strategy") or {}

    expected = {
        "protocol_version": (config.get("protocol_version"), PROTOCOL_VERSION),
        "data.universe": (data.get("universe"), "csi300"),
        "data.benchmark": (data.get("benchmark"), "SH000300"),
        "data.fields": (tuple(data.get("fields") or ()), FIELDS),
        "data.max_lookback": (data.get("max_lookback"), 120),
        "target.name": (target.get("name"), "label_10d_open_to_open"),
        "target.price_field": (target.get("price_field"), "open"),
        "target.horizon": (target.get("horizon"), 10),
        "target.expression": (target.get("expression"), TARGET_EXPRESSION),
        "model.class": (model.get("class"), "LinearModel"),
        "model.estimator": (str(model.get("estimator", "")).lower(), "ridge"),
        "model.alpha": (float(model.get("alpha", float("nan"))), 10.0),
        "model.fit_intercept": (model.get("fit_intercept"), False),
        "strategy.class": (strategy.get("class"), "TopkDropoutStrategy"),
        "strategy.topk": (strategy.get("topk"), 50),
        "strategy.n_drop": (strategy.get("n_drop"), 5),
        "strategy.deal_price": (strategy.get("deal_price"), "open"),
        "strategy.account": (strategy.get("account"), 100_000_000),
        "strategy.open_cost": (float(strategy.get("open_cost", float("nan"))), 0.0005),
        "strategy.close_cost": (float(strategy.get("close_cost", float("nan"))), 0.0015),
        "strategy.min_cost": (strategy.get("min_cost"), 5),
    }
    for name, (actual, wanted) in expected.items():
        if actual != wanted:
            errors.append(f"{name}={actual!r}（要求 {wanted!r}）")

    required_segments = {
        "train": ("2010-01-01", "2019-11-30"),
        "valid": ("2020-01-01", "2021-11-30"),
        "test": ("2022-01-01", "2025-12-31"),
    }
    for name, wanted in required_segments.items():
        try:
            actual = _pair(config, name)
        except ProtocolError as exc:
            errors.append(str(exc))
        else:
            if actual != wanted:
                errors.append(f"segments.{name}={actual!r}（要求 {wanted!r}）")

    valid_end = required_segments["valid"][1]
    if str(data.get("mining_end")) != valid_end:
        errors.append(f"data.mining_end 必须等于 valid end {valid_end}")
    history_start = str(data.get("history_start", ""))
    if not history_start or pd.Timestamp(history_start) >= pd.Timestamp(required_segments["train"][0]):
        errors.append("data.history_start 必须早于 train start，用于无前视 warm-up")

    if errors:
        raise ProtocolError("AlphaMining 对齐协议校验失败:\n- " + "\n- ".join(errors))


def load_aligned_protocol(path: str | Path = DEFAULT_ALIGNED_CONFIG) -> dict[str, Any]:
    config = load_yaml(path)
    validate_aligned_protocol(config)
    return config


def assert_search_panel_is_test_free(panel: pd.DataFrame, config: dict[str, Any]) -> None:
    """搜索资产不得含 test 日期；即使调用者误传全量 panel 也立即失败。"""
    if not isinstance(panel.index, pd.MultiIndex) or "datetime" not in panel.index.names:
        raise ProtocolError("mining panel 必须使用 (datetime, instrument) MultiIndex")
    if panel.empty:
        raise ProtocolError("mining panel 为空")
    dates = pd.to_datetime(panel.index.get_level_values("datetime"))
    mining_end = pd.Timestamp((config.get("data") or {})["mining_end"])
    test_start = pd.Timestamp(_pair(config, "test")[0])
    max_date = dates.max()
    if max_date > mining_end or (dates >= test_start).any():
        raise ProtocolError(
            f"搜索 panel 含越界日期 max={max_date.date()}，允许上限={mining_end.date()}；"
            "test 只能由 public_evaluate.py 访问"
        )
    required = [*(config.get("data") or {}).get("fields", []), (config.get("target") or {})["name"]]
    missing = [name for name in required if name not in panel.columns]
    if missing:
        raise ProtocolError(f"搜索 panel 缺少协议字段: {missing}")


def protocol_snapshot(config: dict[str, Any]) -> dict[str, Any]:
    """导出只含可比性关键信息的稳定 manifest。"""
    keys = ("protocol_version", "data", "segments", "target", "model", "strategy", "admission")
    out = {key: deepcopy(config[key]) for key in keys}
    # provider 路径是环境身份，不应被误认为实验超参，也避免泄漏本机目录。
    out["data"].pop("provider_uri", None)
    out["data"].pop("panel_path", None)
    def _jsonable(value: Any) -> Any:
        if isinstance(value, (date, datetime, pd.Timestamp)):
            return str(value)[:10]
        if isinstance(value, dict):
            return {str(k): _jsonable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [_jsonable(v) for v in value]
        return value

    return _jsonable(out)
