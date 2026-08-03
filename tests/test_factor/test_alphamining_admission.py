from __future__ import annotations

import numpy as np
import pandas as pd

from alphaagent.factor.mining.admission import (
    evaluate_alphamining_admission,
    pooled_rank_metrics,
    valid_rank_exposure_neighbors,
)


def _aligned_panel() -> pd.DataFrame:
    dates = pd.date_range("2019-12-20", periods=12, freq="B")
    instruments = [f"S{i:02d}" for i in range(30)]
    index = pd.MultiIndex.from_product([dates, instruments], names=["datetime", "instrument"])
    base = np.arange(len(instruments), dtype=np.float32)
    cross_section = np.tile(base, len(dates))
    labels = np.concatenate(
        [base + ((base % 4) - 1.5) * (0.25 * day) for day in range(len(dates))]
    ).astype(np.float32)
    return pd.DataFrame(
        {
            "open": np.full(len(index), 100.0, dtype=np.float32),
            "close": cross_section + 100.0,
            "label_10d_open_to_open": labels,
        },
        index=index,
    )


def test_pooled_rank_metrics_uses_sample_variance_formula():
    train = {"rank_ic": 0.1, "rank_ic_std": 0.2, "rank_ic_days": 10}
    valid = {"rank_ic": -0.1, "rank_ic_std": 0.2, "rank_ic_days": 10}
    pooled = pooled_rank_metrics(train, valid)
    assert pooled["rank_ic_days"] == 20
    assert abs(pooled["rank_ic"]) < 1e-12


def test_alphamining_gate_uses_train_and_disjoint_valid_only():
    panel = _aligned_panel()
    dates = panel.index.get_level_values("datetime").unique()
    thresholds = {
        "min_coverage": 0.5,
        "min_dates": 2,
        "min_cross_section": 20,
        "train_rank_ic_min": 0.02,
        "train_rank_icir_min": 0.1,
        "pooled_rank_ic_min": 0.02,
        "pooled_rank_icir_min": 0.1,
    }
    result = evaluate_alphamining_admission(
        "DIVIDE($close, $open)",
        panel,
        label_col="label_10d_open_to_open",
        train_range=(str(dates[1].date()), str(dates[4].date())),
        valid_range=(str(dates[7].date()), str(dates[10].date())),
        thresholds=thresholds,
    )
    assert result["passed"]
    assert result["pooled"]["rank_ic_days"] == 8


def test_valid_rank_exposure_dedup_uses_valid_cross_sectional_ranks():
    panel = _aligned_panel()

    class _Catalog:
        @staticmethod
        def list_factor_ids():
            return ["same", "reverse"]

    class _Manifest:
        n_rows = len(panel)

    class _Zoo:
        catalog = _Catalog()
        manifest = _Manifest()

        @staticmethod
        def read_factor(factor_id):
            values = panel["close"].to_numpy()
            return values if factor_id == "same" else -values

    dates = panel.index.get_level_values("datetime").unique()
    result = valid_rank_exposure_neighbors(
        "DIVIDE($close, $open)",
        panel,
        _Zoo(),
        valid_range=(str(dates[5].date()), str(dates[-1].date())),
    )
    assert result["max_abs_corr"] == 1.0
    assert {n["factor_id"] for n in result["top_neighbors"]} == {"same", "reverse"}
