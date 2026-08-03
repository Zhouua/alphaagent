"""将 AlphaAgent 的可移植 DSL 编译并导出为 AlphaMining registry。"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alphaagent.experiment.alphamining import protocol_snapshot, resolve_repo_path
from alphaagent.factor.zoo import FactorZoo

PORTABLE_FIELDS = frozenset({"open", "high", "low", "close", "volume", "vwap"})
MAX_PORTABLE_WINDOW = 120

_QLIB_FUNCTIONS: dict[str, tuple[str, int]] = {
    "DELAY": ("Ref", 2),
    "DELTA": ("Delta", 2),
    "TS_MEAN": ("Mean", 2),
    "TS_SUM": ("Sum", 2),
    "TS_STD": ("Std", 2),
    "TS_VAR": ("Var", 2),
    "TS_MAX": ("Max", 2),
    "TS_MIN": ("Min", 2),
    "TS_MEDIAN": ("Med", 2),
    "TS_RANK": ("Rank", 2),
    "TS_SKEW": ("Skew", 2),
    "TS_KURT": ("Kurt", 2),
    "TS_QUANTILE": ("Quantile", 3),
    "TS_CORR": ("Corr", 3),
    "TS_COV": ("Cov", 3),
    "ABS": ("Abs", 1),
    "LOG": ("Log", 1),
    "SIGN": ("Sign", 1),
    "SQRT": ("Sqrt", 1),
    "POW": ("Power", 2),
    "MAXIMUM": ("Greater", 2),
    "MINIMUM": ("Less", 2),
}
_BINARY_CALLS = {"ADD": "+", "SUBTRACT": "-", "MULTIPLY": "*", "DIVIDE": "/"}
_DOLLAR_FIELD = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")
_WINDOW_ARG = {
    "DELAY": 1,
    "DELTA": 1,
    "TS_MEAN": 1,
    "TS_SUM": 1,
    "TS_STD": 1,
    "TS_VAR": 1,
    "TS_MAX": 1,
    "TS_MIN": 1,
    "TS_MEDIAN": 1,
    "TS_RANK": 1,
    "TS_SKEW": 1,
    "TS_KURT": 1,
    "TS_QUANTILE": 1,
    "TS_CORR": 2,
    "TS_COV": 2,
}


class QlibExportError(ValueError):
    """DSL 无法在 AlphaMining/Qlib 公共评估器中等价重放。"""


@dataclass(frozen=True)
class _Scale:
    price_power: float = 0.0
    volume_power: float = 0.0
    price_shift: bool = False
    volume_shift: bool = False
    unknown: bool = False


def _same_dimension(left: _Scale, right: _Scale) -> bool:
    return left == right and not left.unknown


def _scale_of(node: ast.AST) -> _Scale:
    if isinstance(node, ast.Expression):
        return _scale_of(node.body)
    if isinstance(node, ast.Constant):
        return _Scale()
    if isinstance(node, ast.UnaryOp):
        return _scale_of(node.operand)
    if isinstance(node, ast.Name):
        if node.id in {"open", "high", "low", "close", "vwap"}:
            return _Scale(price_power=1.0)
        if node.id == "volume":
            return _Scale(volume_power=1.0)
        return _Scale(unknown=True)
    if isinstance(node, ast.BinOp):
        left, right = _scale_of(node.left), _scale_of(node.right)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            return left if _same_dimension(left, right) else _Scale(unknown=True)
        if not isinstance(node.op, (ast.Mult, ast.Div)):
            return _Scale(unknown=True)
        if any((left.price_shift, left.volume_shift, right.price_shift, right.volume_shift)):
            return _Scale(unknown=True)
        if left.unknown or right.unknown:
            return _Scale(unknown=True)
        sign = -1.0 if isinstance(node.op, ast.Div) else 1.0
        return _Scale(
            price_power=left.price_power + sign * right.price_power,
            volume_power=left.volume_power + sign * right.volume_power,
        )
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        return _Scale(unknown=True)
    name = node.func.id
    args = [_scale_of(arg) for arg in node.args]
    first = args[0] if args else _Scale(unknown=True)
    if name in {"Rank", "Skew", "Kurt", "Corr", "Sign", "Greater", "Less"}:
        return _Scale()
    if name == "Cov":
        if len(args) < 2 or args[0].unknown or args[1].unknown:
            return _Scale(unknown=True)
        return _Scale(
            price_power=args[0].price_power + args[1].price_power,
            volume_power=args[0].volume_power + args[1].volume_power,
        )
    if name == "Log":
        if first.unknown or first.price_shift or first.volume_shift:
            return _Scale(unknown=True)
        return _Scale(
            price_shift=bool(first.price_power),
            volume_shift=bool(first.volume_power),
        )
    if name in {"Delta", "Std"}:
        return _Scale(first.price_power, first.volume_power, unknown=first.unknown)
    if name == "Var":
        return _Scale(
            2 * first.price_power,
            2 * first.volume_power,
            unknown=first.unknown,
        )
    if name in {"Ref", "Mean", "Sum", "Max", "Min", "Med", "Quantile", "Abs"}:
        return first
    if name == "Sqrt":
        if first.unknown or first.price_shift or first.volume_shift:
            return _Scale(unknown=True)
        return _Scale(first.price_power / 2, first.volume_power / 2)
    if name == "Power":
        if (
            len(node.args) != 2
            or not isinstance(node.args[1], ast.Constant)
            or isinstance(node.args[1].value, bool)
            or not isinstance(node.args[1].value, (int, float))
            or first.unknown
            or first.price_shift
            or first.volume_shift
        ):
            return _Scale(unknown=True)
        exponent = float(node.args[1].value)
        return _Scale(first.price_power * exponent, first.volume_power * exponent)
    return _Scale(unknown=True)


def _assert_scale_invariant(rendered: str) -> None:
    normalized = _DOLLAR_FIELD.sub(r"\1", rendered)
    scale = _scale_of(ast.parse(normalized, mode="eval"))
    if scale.unknown or scale.price_power != 0 or scale.price_shift:
        raise QlibExportError(
            "价格尺度不变性未通过；请使用收益率、比值、归一化价差或 Delta(Log(price))"
        )
    if scale.volume_power != 0 or scale.volume_shift:
        raise QlibExportError("成交量必须先用自身历史均值/分位数等归一化")


class _Compiler:
    def __init__(self, assignments: dict[str, ast.AST]) -> None:
        self.assignments = assignments
        self.stack: set[str] = set()

    def emit(self, node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            if node.id in PORTABLE_FIELDS:
                return f"${node.id}"
            if node.id not in self.assignments:
                raise QlibExportError(f"未定义或不允许的字段/变量: {node.id}")
            if node.id in self.stack:
                raise QlibExportError(f"循环变量引用: {node.id}")
            self.stack.add(node.id)
            try:
                return self.emit(self.assignments[node.id])
            finally:
                self.stack.remove(node.id)

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise QlibExportError(f"只允许数值常量，得到 {node.value!r}")
            return repr(node.value)

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            sign = "-" if isinstance(node.op, ast.USub) else "+"
            return f"({sign}{self.emit(node.operand)})"

        if isinstance(node, ast.BinOp):
            symbols = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
            symbol = symbols.get(type(node.op))
            if symbol is None:
                raise QlibExportError(f"不支持的中缀运算: {type(node.op).__name__}")
            return f"({self.emit(node.left)} {symbol} {self.emit(node.right)})"

        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            raise QlibExportError(f"不支持的语法节点: {type(node).__name__}")
        name = node.func.id
        if node.keywords:
            raise QlibExportError(f"{name} 不允许关键字参数")
        if name in _BINARY_CALLS:
            if len(node.args) != 2:
                raise QlibExportError(f"{name} 要求 2 个参数")
            return f"({self.emit(node.args[0])} {_BINARY_CALLS[name]} {self.emit(node.args[1])})"
        if name == "NEG":
            if len(node.args) != 1:
                raise QlibExportError("NEG 要求 1 个参数")
            return f"(-{self.emit(node.args[0])})"
        if name == "TS_PCTCHANGE":
            if len(node.args) != 2:
                raise QlibExportError("TS_PCTCHANGE 要求 2 个参数")
            window_value = _positive_int(node.args[1], "TS_PCTCHANGE window")
            value, window = self.emit(node.args[0]), str(window_value)
            return f"(({value} / Ref({value}, {window})) - 1)"
        target = _QLIB_FUNCTIONS.get(name)
        if target is None:
            hint = "；截面 RANK/CS_* 统一由公共评估器的 CSRankNorm 完成" if name == "RANK" or name.startswith("CS_") else ""
            raise QlibExportError(f"非 Qlib 可移植算子: {name}{hint}")
        qlib_name, arity = target
        if len(node.args) != arity:
            raise QlibExportError(f"{name} 要求 {arity} 个参数，得到 {len(node.args)}")
        window_arg = _WINDOW_ARG.get(name)
        if window_arg is not None:
            value = _positive_int(node.args[window_arg], f"{name} window")
            if name == "TS_SKEW" and value < 3:
                raise QlibExportError("TS_SKEW window 必须 >= 3")
            if name == "TS_KURT" and value < 4:
                raise QlibExportError("TS_KURT window 必须 >= 4")
        if name == "TS_QUANTILE":
            q = _number(node.args[2], "TS_QUANTILE q")
            if not 0.0 <= q <= 1.0:
                raise QlibExportError("TS_QUANTILE q 必须在 [0, 1]")
        if name == "POW":
            _number(node.args[1], "POW exponent")
        return f"{qlib_name}({', '.join(self.emit(arg) for arg in node.args)})"


def _number(node: ast.AST, label: str) -> float:
    if not isinstance(node, ast.Constant) or isinstance(node.value, bool) or not isinstance(
        node.value, (int, float)
    ):
        raise QlibExportError(f"{label} 必须是数值常量")
    return float(node.value)


def _positive_int(node: ast.AST, label: str) -> int:
    value = _number(node, label)
    if not value.is_integer() or value < 1:
        raise QlibExportError(f"{label} 必须是正整数")
    result = int(value)
    if result > MAX_PORTABLE_WINDOW:
        raise QlibExportError(f"{label} 不能超过 {MAX_PORTABLE_WINDOW}")
    return result


def compile_alphaagent_to_qlib(expr: str) -> str:
    """编译多行 AlphaAgent DSL；赋值会内联成一个 Qlib 表达式。"""
    if "@" in expr:
        raise QlibExportError("公共 Qlib 协议不支持 AlphaAgent @1w 辅周期语法")
    normalized = _DOLLAR_FIELD.sub(r"\1", expr)
    try:
        tree = ast.parse(normalized, mode="exec")
    except SyntaxError as exc:
        raise QlibExportError(f"DSL 不是可导出的表达式: {exc}") from exc

    assignments: dict[str, ast.AST] = {}
    final: ast.AST | None = None
    for i, stmt in enumerate(tree.body):
        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                raise QlibExportError("赋值左侧必须是单个变量名")
            if final is not None:
                raise QlibExportError("最终表达式之后不能再赋值")
            name = stmt.targets[0].id
            if name in PORTABLE_FIELDS:
                raise QlibExportError(f"不能覆盖公共字段: {name}")
            if name in assignments:
                raise QlibExportError(f"可移植 DSL 不允许重复赋值: {name}")
            assignments[name] = stmt.value
        elif isinstance(stmt, ast.Expr) and i == len(tree.body) - 1:
            final = stmt.value
        else:
            raise QlibExportError("只允许变量赋值，且最后一行必须是因子表达式")
    if final is None:
        raise QlibExportError("缺少最后一行因子表达式")
    rendered = _Compiler(assignments).emit(final)
    if not any(f"${field}" in rendered for field in PORTABLE_FIELDS):
        raise QlibExportError("顶层因子不能是纯常量")
    _assert_scale_invariant(rendered)
    return rendered


def portable_prompt_instructions(config: dict[str, Any]) -> str:
    """追加到挖掘 system prompt，确保提交物可被公共评估器重放。"""
    target = config["target"]
    train = config["segments"]["train"]
    valid = config["segments"]["valid"]
    functions = ", ".join(sorted([*_QLIB_FUNCTIONS, *_BINARY_CALLS, "NEG", "TS_PCTCHANGE"]))
    return f"""# AlphaMining 对齐模式（强制）

- 协议：`{config['protocol_version']}`；搜索只能使用 train `{train[0]}..{train[1]}` 与 valid `{valid[0]}..{valid[1]}`，不得请求、猜测或讨论 test 表现。
- 目标：`{target['name']}` = `{target['expression']}`，即 T+1 OPEN 买入、T+11 OPEN 卖出。
- 因子只能引用 `$open/$high/$low/$close/$volume/$vwap`；禁止 `$adj_*`、`$ret`、`$amount`、市值、行业、基本面和 `@1w`。
- 价格必须做收益率/比值/价差归一化；成交量必须相对自身历史归一化，禁止原始价格或原始成交量水平直接入库。
- 只允许以下可导出算子：{functions}。
- 禁止 `RANK` 与全部 `CS_*`。公共评估器会对每个特征统一执行 `ProcessInf -> CSRankNorm -> Fillna(0)`，在表达式中提前做截面处理会破坏公平性。
- 提交门槛按 AlphaMining：train 与 pooled(train∪valid) 的 `|RankIC| >= 0.02`、`|RankICIR| >= 0.1`；valid 不单独否决，2019-12 embargo 不进入 pooled。
- 最终组合模型和策略不在搜索中调参：Qlib Ridge(alpha=10, fit_intercept=false) + TopkDropout(50/5)，开盘成交。
"""


def _load_mining_registry(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def export_alphamining_registry(
    factorlib_path: str | Path,
    config: dict[str, Any],
    *,
    output: str | Path | None = None,
    manifest_path: str | Path | None = None,
    skip_incompatible: bool = False,
) -> dict[str, Any]:
    """导出 AlphaMining 可直接 load_factor_specs 的 JSON list 与协议 manifest。"""
    zoo = FactorZoo.open(resolve_repo_path(factorlib_path))
    mining_cfg = config["mining"]
    metadata = _load_mining_registry(resolve_repo_path(mining_cfg["registry_path"]))
    records: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    seen: set[str] = set()
    for factor_id in zoo.catalog.list_factor_ids():
        meta = zoo.catalog.get(factor_id)
        if meta is None:
            continue
        try:
            qlib_expr = compile_alphaagent_to_qlib(meta.expr)
        except QlibExportError as exc:
            if not skip_incompatible:
                raise QlibExportError(f"{factor_id}: {exc}") from exc
            skipped.append({"factor_id": factor_id, "reason": str(exc)})
            continue
        if qlib_expr in seen:
            skipped.append({"factor_id": factor_id, "reason": "duplicate_qlib_expression"})
            continue
        seen.add(qlib_expr)
        source = metadata.get(factor_id) if isinstance(metadata.get(factor_id), dict) else {}
        comment = str(source.get("comment") or "")
        gate = ((source.get("ingest_metrics") or {}).get("alphamining_gate") or {})
        if gate.get("passed") is not True:
            reason = "missing_passed_alphamining_admission"
            if not skip_incompatible:
                raise QlibExportError(f"{factor_id}: {reason}")
            skipped.append({"factor_id": factor_id, "reason": reason})
            continue
        pooled = gate.get("pooled") or {}
        records.append(
            {
                "id": len(records) + 1,
                "name": factor_id,
                "qlib_expr": qlib_expr,
                "hypothesis": {"statement": comment, "mechanism": comment},
                "families": [],
                "metrics_pooled": {
                    "rank_ic": pooled.get("rank_ic"),
                    "rank_icir": pooled.get("rank_icir"),
                    "rank_ic_days": pooled.get("rank_ic_days"),
                },
                "rationale": comment,
                "protocol_version": config["protocol_version"],
                "source": "AlphaAgent",
            }
        )
    if not records:
        raise QlibExportError("没有可导出的因子")

    out = resolve_repo_path(output or config["export"]["registry_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(records, ensure_ascii=False, indent=2) + "\n"
    out.write_text(payload, encoding="utf-8")
    manifest_out = resolve_repo_path(manifest_path or config["export"]["manifest_path"])
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "alphamining-factor-registry-v1",
        "method": "AlphaAgent",
        "factor_count": len(records),
        "skipped": skipped,
        "registry_path": str(out),
        "registry_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "protocol": protocol_snapshot(config),
        "search_data_max": str(config["data"]["mining_end"]),
        "contains_test_metrics": False,
    }
    manifest_out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"registry": out, "manifest": manifest_out, **manifest}
