"""比较由同一 AlphaMining 公共评估器生成的因子库报告。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

_PROTOCOL_KEYS = (
    "ruler",
    "ridge_kwargs",
    "label",
    "label_expr",
    "segment",
    "pool",
    "benchmark",
    "topk",
    "n_drop",
    "cost_open",
    "cost_close",
    "min_cost",
    "account",
)


def _load(path: Path, label: str) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    missing = {"meta", "signal", "portfolio", "curves"}.difference(report)
    if missing:
        raise ValueError(f"{path} 不是 AlphaMining report，缺少 {sorted(missing)}")
    report["display_name"] = label
    return report


def _assert_same_protocol(reports: list[dict[str, Any]]) -> None:
    base = reports[0]
    errors: list[str] = []
    for report in reports[1:]:
        for key in _PROTOCOL_KEYS:
            if base["meta"].get(key) != report["meta"].get(key):
                errors.append(
                    f"{key}: {base['display_name']}={base['meta'].get(key)!r}, "
                    f"{report['display_name']}={report['meta'].get(key)!r}"
                )
    if errors:
        raise ValueError("公共报告协议不一致:\n" + "\n".join(errors))


def _factor_count(report: dict[str, Any]) -> int | None:
    source = report.get("feature_source") or {}
    path = source.get("path")
    if not path:
        return None
    try:
        records = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return len(records) if isinstance(records, list) else None


def compare_public_reports(
    named_reports: list[tuple[str, Path]],
    output_dir: str | Path,
    *,
    horizon: str = "10",
    view: str = "net",
) -> Path:
    reports = [_load(Path(path), name) for name, path in named_reports]
    _assert_same_protocol(reports)
    rows: list[dict[str, Any]] = []
    for report in reports:
        signal = report["signal"][horizon]
        portfolio = report["portfolio"][view]
        rows.append(
            {
                "method": report["display_name"],
                "factor_count": _factor_count(report),
                "IC": signal["ic"],
                "ICIR": signal["icir"],
                "RankIC": signal["rank_ic"],
                "RankICIR": signal["rank_icir"],
                "AR": portfolio["ar"],
                "AER": portfolio["aer"],
                "MDD": portfolio["mdd"],
                "ExcessMDD": portfolio["mdd_excess"],
                "Sharpe": portfolio["sharpe"],
                "IR": portfolio["ir"],
                "CR": portfolio["cr"],
                "Turnover": report["portfolio"].get("turnover_daily"),
            }
        )
    frame = pd.DataFrame(rows).set_index("method")
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "comparison.csv")
    (output / "comparison.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    columns = list(frame.columns)
    lines = [
        "# AlphaAgent vs AlphaMining",
        "",
        f"- segment: `{reports[0]['meta']['segment']}`",
        f"- target: `{reports[0]['meta']['label_expr']}`",
        f"- ruler: `{reports[0]['meta']['ruler']}` {reports[0]['meta'].get('ridge_kwargs')}",
        f"- portfolio: TopkDropout {reports[0]['meta']['topk']}/{reports[0]['meta']['n_drop']}",
        "",
        "| Method | " + " | ".join(columns) + " |",
        "|---|" + "|".join("---:" for _ in columns) + "|",
    ]
    for method, row in frame.iterrows():
        values = ["" if pd.isna(v) else (str(int(v)) if key == "factor_count" else f"{float(v):.4f}") for key, v in row.items()]
        lines.append(f"| {method} | " + " | ".join(values) + " |")
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import PercentFormatter

        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        frame[["IC", "RankIC", "ICIR", "RankICIR"]].plot.bar(ax=axes[0, 0], rot=0)
        axes[0, 0].set_title("10-day signal quality")
        frame[["AR", "AER", "Sharpe", "IR", "CR"]].plot.bar(ax=axes[0, 1], rot=0)
        axes[0, 1].set_title("Net portfolio metrics")
        for report in reports:
            name = report["display_name"]
            net = pd.Series(report["curves"]["cum_net"], dtype=float)
            net.index = pd.to_datetime(net.index)
            excess = pd.Series(report["curves"]["cum_excess"], dtype=float)
            excess.index = pd.to_datetime(excess.index)
            axes[1, 0].plot(net.index, net.values, label=name)
            axes[1, 1].plot(excess.index, excess.values, label=name)
        bench = pd.Series(reports[0]["curves"]["cum_bench"], dtype=float)
        bench.index = pd.to_datetime(bench.index)
        axes[1, 0].plot(bench.index, bench.values, "--", color="#888", label=reports[0]["meta"]["benchmark"])
        axes[1, 0].set_title("Cumulative net return")
        axes[1, 1].set_title("Cumulative net excess")
        for axis in axes.flat:
            axis.axhline(0, color="black", linewidth=0.8)
            axis.grid(axis="y", alpha=0.25)
        for axis in axes[1]:
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
            axis.legend()
        fig.suptitle("Factor-library comparison under one AlphaMining public evaluator")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(output / "comparison.png", dpi=160)
        plt.close(fig)
    except ImportError:
        pass
    return output
