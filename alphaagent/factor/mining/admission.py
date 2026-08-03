"""AlphaMining Gate 1/2 的本地等价实现（只读 train/valid）。"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from alphaagent.data.panel import slice_panel
from alphaagent.dsl import eval_factor
from alphaagent.factor.align import align_series_to_panel
from alphaagent.factor.metrics import cross_sectional_rank_ic
from alphaagent.factor.qlib_export import compile_alphaagent_to_qlib

if TYPE_CHECKING:
    from alphaagent.factor.zoo import FactorZoo

_STD_EPS = 1e-10


def _quality_reasons(
    factor: pd.Series,
    *,
    min_coverage: float,
    min_dates: int,
    min_cross_section: int,
) -> list[str]:
    if factor.empty:
        return ["empty_signal"]
    values = factor.to_numpy(dtype=float, copy=False)
    finite = np.isfinite(values)
    coverage = float(finite.mean())
    reasons: list[str] = []
    if coverage < min_coverage:
        return [f"finite_coverage:{coverage:.4f}<{min_coverage:.4f}"]
    clean = factor[finite]
    if clean.nunique(dropna=True) <= 1:
        reasons.append("constant_signal")
    counts = clean.groupby(level="datetime").size()
    if len(counts) < min_dates:
        reasons.append(f"valid_dates:{len(counts)}<{min_dates}")
    median_cs = float(counts.median()) if len(counts) else 0.0
    if median_cs < min_cross_section:
        reasons.append(f"median_cross_section:{median_cs:.0f}<{min_cross_section}")
    return reasons


def _rank_metrics(factor: pd.Series, label: pd.Series) -> dict[str, float | int]:
    daily = cross_sectional_rank_ic(factor, label, min_pairs=2)
    finite = daily[np.isfinite(daily.to_numpy(dtype=float, copy=False))]
    n = int(len(finite))
    mean = float(finite.mean()) if n else 0.0
    std = float(finite.std(ddof=1)) if n > 1 else 0.0
    return {
        "rank_ic": mean,
        "rank_icir": mean / std if std > _STD_EPS else 0.0,
        "rank_ic_days": n,
        "rank_ic_std": std,
    }


def pooled_rank_metrics(train: dict[str, Any], valid: dict[str, Any]) -> dict[str, float | int]:
    """与 AlphaMining stat_gate.pooled_rank_metrics 相同的样本方差合并。"""
    n1, n2 = int(train.get("rank_ic_days", 0)), int(valid.get("rank_ic_days", 0))
    m1, m2 = float(train.get("rank_ic", 0.0)), float(valid.get("rank_ic", 0.0))
    s1, s2 = float(train.get("rank_ic_std", 0.0)), float(valid.get("rank_ic_std", 0.0))
    n = n1 + n2
    if n == 0:
        return {"rank_ic": 0.0, "rank_icir": 0.0, "rank_ic_days": 0}
    mean = (n1 * m1 + n2 * m2) / n
    ss = (
        max(n1 - 1, 0) * s1 * s1
        + max(n2 - 1, 0) * s2 * s2
        + n1 * (m1 - mean) ** 2
        + n2 * (m2 - mean) ** 2
    )
    std = math.sqrt(ss / (n - 1)) if n > 1 else 0.0
    return {
        "rank_ic": mean,
        "rank_icir": mean / std if std > _STD_EPS else 0.0,
        "rank_ic_days": n,
    }


def _rank_gate_reasons(
    train: dict[str, Any],
    pooled: dict[str, Any],
    thresholds: dict[str, Any],
) -> list[str]:
    checks = (
        ("train_rank_ic", train["rank_ic"], thresholds["train_rank_ic_min"]),
        ("train_rank_icir", train["rank_icir"], thresholds["train_rank_icir_min"]),
        ("pooled_rank_ic", pooled["rank_ic"], thresholds["pooled_rank_ic_min"]),
        ("pooled_rank_icir", pooled["rank_icir"], thresholds["pooled_rank_icir_min"]),
    )
    return [f"{name}_floor:{abs(float(value)):.4f}<{float(floor):.4f}" for name, value, floor in checks if abs(float(value)) < float(floor)]


def evaluate_alphamining_admission(
    expr: str,
    panel: pd.DataFrame,
    *,
    label_col: str,
    train_range: tuple[str, str],
    valid_range: tuple[str, str],
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    """先做可移植编译，再在明确的 train/valid 并集上执行 Gate 1/2。"""
    qlib_expr = compile_alphaagent_to_qlib(expr)
    full = slice_panel(panel.sort_index(), end=valid_range[1])
    out = eval_factor(expr, full)
    if not isinstance(out, pd.Series):
        raise TypeError(f"因子输出须为 Series，得到 {type(out)!r}")
    values = align_series_to_panel(out, full)
    factor_full = pd.Series(values, index=full.index, name="factor", dtype=np.float32)

    split_results: dict[str, dict[str, Any]] = {}
    reasons: list[str] = []
    for name, (start, end) in (("train", train_range), ("valid", valid_range)):
        sub = slice_panel(full, start=start, end=end)
        factor = factor_full.reindex(sub.index)
        quality = _quality_reasons(
            factor,
            min_coverage=float(thresholds["min_coverage"]),
            min_dates=int(thresholds["min_dates"]),
            min_cross_section=int(thresholds["min_cross_section"]),
        )
        reasons.extend(f"{name}_{reason}" for reason in quality)
        split_results[name] = {
            **_rank_metrics(factor, sub[label_col]),
            "coverage": float(np.isfinite(factor.to_numpy(dtype=float, copy=False)).mean()),
            "quality_reasons": quality,
        }

    pooled = pooled_rank_metrics(split_results["train"], split_results["valid"])
    if not reasons:
        reasons.extend(_rank_gate_reasons(split_results["train"], pooled, thresholds))
    return {
        "passed": not reasons,
        "reasons": reasons,
        "qlib_expr": qlib_expr,
        "train": split_results["train"],
        "valid": split_results["valid"],
        "pooled": pooled,
    }


def valid_rank_exposure_neighbors(
    expr: str,
    panel: pd.DataFrame,
    zoo: FactorZoo,
    *,
    valid_range: tuple[str, str],
    exclude_factor_id: str | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """按 AlphaMining 口径比较 valid 截面百分位 Rank 暴露的整体相关性。"""
    ordered = panel.sort_index()
    if len(ordered) != zoo.manifest.n_rows:
        raise ValueError(f"panel 行数 {len(ordered)} != 因子库 n_rows {zoo.manifest.n_rows}")
    valid_panel = slice_panel(ordered, start=valid_range[0], end=valid_range[1])
    if valid_panel.empty:
        raise ValueError("valid panel 为空")

    out = eval_factor(expr, slice_panel(ordered, end=valid_range[1]))
    if not isinstance(out, pd.Series):
        raise TypeError(f"因子输出须为 Series，得到 {type(out)!r}")
    candidate = out.reindex(valid_panel.index)
    candidate_rank = candidate.groupby(level="datetime").rank(method="average", pct=True)

    neighbors: list[dict[str, float | str]] = []
    for factor_id in zoo.catalog.list_factor_ids():
        if factor_id == exclude_factor_id:
            continue
        existing = pd.Series(zoo.read_factor(factor_id), index=ordered.index, dtype=float)
        existing_rank = existing.reindex(valid_panel.index).groupby(level="datetime").rank(
            method="average", pct=True
        )
        corr = candidate_rank.corr(existing_rank)
        if corr is not None and math.isfinite(float(corr)):
            neighbors.append({"factor_id": factor_id, "corr": float(corr)})
    neighbors.sort(key=lambda item: abs(float(item["corr"])), reverse=True)
    kept = neighbors[: max(0, int(top_k))]
    return {
        "metric": "valid_rank_exposure_corr",
        "max_abs_corr": abs(float(neighbors[0]["corr"])) if neighbors else 0.0,
        "top_neighbors": kept,
    }
