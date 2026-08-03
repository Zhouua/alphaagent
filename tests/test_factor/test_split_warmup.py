from __future__ import annotations

import pandas as pd

from alphaagent.factor.mining.context import StockEvalContext
from alphaagent.factor.mining.session import StockEvalSession


def test_valid_split_keeps_past_for_rolling_warmup(tmp_path):
    dates = pd.date_range("2019-12-30", periods=5, freq="B")
    index = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["datetime", "instrument"])
    panel = pd.DataFrame({"close": range(len(index))}, index=index)
    ctx = StockEvalContext(
        panel_path=tmp_path / "unused.parquet",
        train_start="2019-12-30",
        train_end="2019-12-31",
        val_start="2020-01-01",
        val_end="2020-01-03",
        history_start="2019-12-30",
    )
    session = StockEvalSession("s", ctx, panel)
    eval_panel, metric_panel, start, _ = session.get_split_panels("val")
    assert eval_panel.index.get_level_values("datetime").min() < pd.Timestamp(start)
    assert metric_panel.index.get_level_values("datetime").min() >= pd.Timestamp(start)

