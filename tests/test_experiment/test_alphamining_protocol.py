from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from alphaagent.experiment import (
    ProtocolError,
    assert_search_panel_is_test_free,
    load_aligned_protocol,
    protocol_snapshot,
)
from alphaagent.experiment.alphamining import validate_aligned_protocol


def _panel(end: str) -> pd.DataFrame:
    dates = pd.date_range("2021-11-25", end, freq="B")
    index = pd.MultiIndex.from_product([dates, ["SH600000"]], names=["datetime", "instrument"])
    columns = ["open", "high", "low", "close", "volume", "vwap", "label_10d_open_to_open"]
    return pd.DataFrame(np.ones((len(index), len(columns))), index=index, columns=columns)


def test_aligned_protocol_is_exact_and_jsonable():
    config = load_aligned_protocol()
    assert config["target"]["expression"] == "Ref($open, -11) / Ref($open, -1) - 1"
    assert config["model"]["alpha"] == 10.0
    assert config["strategy"]["topk"] == 50
    assert protocol_snapshot(config)["segments"]["test"] == ["2022-01-01", "2025-12-31"]


def test_protocol_rejects_ruler_drift():
    config = deepcopy(load_aligned_protocol())
    config["model"]["alpha"] = 1.0
    with pytest.raises(ProtocolError, match="model.alpha"):
        validate_aligned_protocol(config)


def test_search_panel_guard_rejects_test_rows():
    config = load_aligned_protocol()
    assert_search_panel_is_test_free(_panel("2021-11-30"), config)
    with pytest.raises(ProtocolError, match="test 只能"):
        assert_search_panel_is_test_free(_panel("2022-01-03"), config)

