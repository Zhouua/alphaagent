from __future__ import annotations

import json
from copy import deepcopy

import numpy as np
import pytest

from alphaagent.experiment import load_aligned_protocol
from alphaagent.factor.qlib_export import (
    QlibExportError,
    compile_alphaagent_to_qlib,
    export_alphamining_registry,
)
from alphaagent.factor.zoo import FactorStatus


def test_compile_multiline_portable_dsl_to_qlib():
    expr = """ret5 = TS_PCTCHANGE($close, 5)
vol20 = TS_STD(ret5, 20)
DIVIDE(ret5, ADD(vol20, 0.001))"""
    compiled = compile_alphaagent_to_qlib(expr)
    assert "$close" in compiled
    assert "Ref($close, 5)" in compiled
    assert "Std(" in compiled
    assert "DIVIDE" not in compiled


@pytest.mark.parametrize(
    "expr, message",
    [
        ("CS_ZSCORE($close)", "非 Qlib 可移植算子"),
        ("RANK($close)", "CSRankNorm"),
        ("TS_MEAN($amount, 20)", "不允许的字段"),
        ("TS_MEAN($close@1w, 4)", "@1w"),
        ("EMA($close, 20)", "非 Qlib 可移植算子"),
        ("TS_MEAN($close, $volume)", "window 必须是数值常量"),
        ("TS_MEAN($close, 121)", "window 不能超过 120"),
        ("TS_KURT($close, 3)", "window 必须 >= 4"),
        ("TS_MEAN($close, 20)", "价格尺度不变性"),
        ("TS_MEAN($volume, 20)", "成交量必须"),
    ],
)
def test_compile_rejects_non_common_protocol(expr, message):
    with pytest.raises(QlibExportError, match=message):
        compile_alphaagent_to_qlib(expr)


def test_export_registry_is_alphamining_compatible_and_test_free(mini_factorlib, tmp_path):
    zoo = mini_factorlib
    values = np.arange(zoo.manifest.n_rows, dtype=np.float32)
    zoo.append_factor(
        factor_id="portable_close_mean",
        name="portable_close_mean",
        expr="DIVIDE($close, TS_MEAN($close, 2))",
        values=values,
        status=FactorStatus.full,
    )
    config = deepcopy(load_aligned_protocol())
    config["mining"]["registry_path"] = str(tmp_path / "mining.json")
    config["export"]["registry_path"] = str(tmp_path / "registry.json")
    config["export"]["manifest_path"] = str(tmp_path / "manifest.json")
    config_path = tmp_path / "mining.json"
    config_path.write_text(
        json.dumps(
            {
                "portable_close_mean": {
                    "comment": "two-day price smoothing",
                    "ingest_metrics": {
                        "alphamining_gate": {
                            "passed": True,
                            "pooled": {"rank_ic": 0.03, "rank_icir": 0.2, "rank_ic_days": 100},
                        }
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    result = export_alphamining_registry(zoo.paths.root, config)
    registry = json.loads(result["registry"].read_text(encoding="utf-8"))
    manifest = json.loads(result["manifest"].read_text(encoding="utf-8"))
    assert registry[0]["name"] == "portable_close_mean"
    assert registry[0]["qlib_expr"] == "($close / Mean($close, 2))"
    assert manifest["contains_test_metrics"] is False
    assert manifest["search_data_max"] == "2021-11-30"
