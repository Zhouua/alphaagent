"""挖掘会话内因子交付入库。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from alphaagent.factor.types import IngestPolicy
from alphaagent.factor.ingest import ingest_factor, load_panel_for_zoo
from alphaagent.factor.types import IngestResult
from alphaagent.factor.mining.service import StockEvalService
from alphaagent.factor.zoo import DEFAULT_FACTORLIB_ROOT, FactorZoo
from alphaagent.factor.zoo.realign import panel_paths_match, realign_factorlib_to_panel
from alphaagent.factor.mining.registry_io import upsert_mining_registry
from alphaagent.factor.mining.admission import (
    evaluate_alphamining_admission,
    valid_rank_exposure_neighbors,
)


def slug_factor_id(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", str(name).strip().lower())
    return re.sub(r"_+", "_", s).strip("_") or "factor"


CS_PEARSON_AUTOCORR_MIN = 0.6


def check_delivery_metrics(metrics: dict[str, Any]) -> tuple[bool, list[str]]:
    """全区间入库指标是否达到保留级候选门槛。"""
    reasons: list[str] = []
    ic = metrics.get("ic")
    if ic is None or abs(float(ic)) < 0.005:
        reasons.append("ic")
    icir = metrics.get("icir")
    if icir is None or abs(float(icir)) <= 0.1:
        reasons.append("icir")
    rank_ic = metrics.get("rank_ic")
    if rank_ic is None or abs(float(rank_ic)) < 0.005:
        reasons.append("rank_ic")
    cov = metrics.get("coverage")
    if cov is None or float(cov) <= 0.9:
        reasons.append("coverage")
    cs_auto = metrics.get("cs_pearson_autocorr")
    if cs_auto is None or float(cs_auto) <= CS_PEARSON_AUTOCORR_MIN:
        reasons.append("cs_pearson_autocorr")
    return len(reasons) == 0, reasons


class FactorSubmitService:
    """将保留级候选提交至 factorzoo（train-start ~ val-end 求值、指标、截面去重）。"""

    def __init__(
        self,
        service: StockEvalService,
        *,
        factorlib_path: Path,
        registry_path: Path,
        expr_dir: Path,
        repo_root: Path,
        max_cs_corr: float = 0.8,
        similar_top_k: int = 3,
        overwrite: bool = False,
        auto_realign_panel: bool = True,
        admission_profile: str = "legacy",
        admission_thresholds: dict[str, float | int] | None = None,
    ) -> None:
        self.service = service
        self.factorlib_path = Path(factorlib_path).expanduser().resolve()
        self.registry_path = Path(registry_path).expanduser().resolve()
        self.expr_dir = Path(expr_dir).expanduser().resolve()
        self.repo_root = Path(repo_root).resolve()
        self.max_cs_corr = max_cs_corr
        self.similar_top_k = similar_top_k
        self.overwrite = overwrite
        self.auto_realign_panel = auto_realign_panel
        self.admission_profile = admission_profile
        self.admission_thresholds = dict(admission_thresholds or {})

    def submit(
        self,
        session_id: str,
        *,
        multi_line_expr: str,
        factor_name: str,
        comment: str,
    ) -> dict[str, Any]:
        expr = multi_line_expr.strip()
        if not expr:
            return {
                "ok": False,
                "stored": False,
                "error": "multi_line_expr_required_non_empty_string",
                "error_type": "ToolArgumentsError",
            }
        if not str(comment).strip():
            return {
                "ok": False,
                "stored": False,
                "error": "comment_required_non_empty_string",
                "error_type": "ToolArgumentsError",
            }

        factor_id = slug_factor_id(factor_name)
        name = str(factor_name).strip() or factor_id

        try:
            session = self.service.sessions.get(session_id)
        except KeyError:
            return {
                "ok": False,
                "stored": False,
                "error": f"session_not_found: {session_id}",
                "error_type": "SessionError",
            }

        ctx = session.ctx
        aligned_gate: dict[str, Any] | None = None
        if self.admission_profile == "alphamining":
            try:
                aligned_gate = evaluate_alphamining_admission(
                    expr,
                    session.panel,
                    label_col=ctx.label_col,
                    train_range=(ctx.train_start, ctx.train_end),
                    valid_range=(ctx.val_start, ctx.val_end),
                    thresholds=self.admission_thresholds,
                )
            except Exception as exc:  # noqa: BLE001
                return {
                    "ok": False,
                    "stored": False,
                    "error": f"alphamining_admission_error: {exc}",
                    "error_type": type(exc).__name__,
                }
            if not aligned_gate["passed"]:
                return {
                    "ok": False,
                    "stored": False,
                    "error": "alphamining_gate_failed",
                    "error_type": "DeliveryCheckError",
                    "delivery_check": {
                        "profile": "alphamining",
                        "passed": False,
                        "fail_reasons": aligned_gate["reasons"],
                    },
                    "alphamining_gate": aligned_gate,
                }
        try:
            zoo = FactorZoo.open(self.factorlib_path)
        except FileNotFoundError as e:
            return {
                "ok": False,
                "stored": False,
                "error": f"factorlib_not_initialized: {self.factorlib_path}",
                "error_type": "FactorLibError",
                "detail": str(e),
            }

        try:
            panel = load_panel_for_zoo(zoo, panel_path=ctx.panel_path)
        except ValueError as e:
            if not self.auto_realign_panel:
                return {
                    "ok": False,
                    "stored": False,
                    "error": str(e),
                    "error_type": "PanelMismatchError",
                }
            zoo_panel = Path(zoo.manifest.panel_path)
            if not panel_paths_match(ctx.panel_path, zoo_panel):
                return {
                    "ok": False,
                    "stored": False,
                    "error": (
                        f"{e}; panel 路径不一致: session={ctx.panel_path} zoo={zoo_panel}，"
                        "请用 --panel 与因子库相同文件，或重新 init_factorlib"
                    ),
                    "error_type": "PanelMismatchError",
                }
            try:
                from alphaagent.data.panel import load_panel as _load_panel

                full_panel = _load_panel(ctx.panel_path).sort_index()
                realign_info = realign_factorlib_to_panel(
                    self.factorlib_path,
                    panel=full_panel,
                    panel_path=ctx.panel_path,
                )
                zoo = FactorZoo.open(self.factorlib_path)
                panel = full_panel
            except Exception as exc:  # noqa: BLE001
                return {
                    "ok": False,
                    "stored": False,
                    "error": f"panel_realign_failed: {exc}",
                    "error_type": "PanelRealignError",
                }
        else:
            realign_info = None

        if realign_info is None and len(panel) != zoo.manifest.n_rows:
            return {
                "ok": False,
                "stored": False,
                "error": (
                    f"panel 行数 {len(panel)} != 库 n_rows {zoo.manifest.n_rows}；"
                    "请用相同 panel 初始化库，或仅用于调试切片"
                ),
                "error_type": "PanelMismatchError",
            }

        aligned_similarity: dict[str, Any] | None = None
        if aligned_gate is not None:
            try:
                aligned_similarity = valid_rank_exposure_neighbors(
                    expr,
                    panel,
                    zoo,
                    valid_range=(ctx.val_start, ctx.val_end),
                    exclude_factor_id=factor_id,
                    top_k=self.similar_top_k,
                )
            except Exception as exc:  # noqa: BLE001
                return {
                    "ok": False,
                    "stored": False,
                    "error": f"alphamining_dedup_error: {exc}",
                    "error_type": type(exc).__name__,
                }
            if aligned_similarity["max_abs_corr"] >= self.max_cs_corr:
                return {
                    "ok": False,
                    "stored": False,
                    "error": (
                        f"valid_rank_exposure_corr={aligned_similarity['max_abs_corr']:.4f} "
                        f">= {self.max_cs_corr}"
                    ),
                    "error_type": "DuplicateFactorError",
                    "similarity": aligned_similarity,
                    "alphamining_gate": aligned_gate,
                }

        # 对齐模式已用 valid Rank 暴露去重；不再让旧的全期原值相关门额多加一票。
        ingest_max_corr = 1.01 if aligned_gate is not None else self.max_cs_corr
        result = ingest_factor(
            zoo,
            factor_id=factor_id,
            name=name,
            expr=expr,
            panel=panel,
            policy=IngestPolicy.from_context(ctx, max_cs_corr=ingest_max_corr, similar_top_k=self.similar_top_k),
            overwrite=self.overwrite,
        )

        if aligned_gate is not None:
            delivery_ok, delivery_reasons = True, []
            result.metrics["alphamining_gate"] = aligned_gate
            result.similarity = aligned_similarity
        else:
            delivery_ok, delivery_reasons = check_delivery_metrics(result.metrics)
        rolled_back = False
        if result.stored and not delivery_ok:
            zoo.delete_factor(factor_id)
            rolled_back = True
            result = IngestResult(
                factor_id=result.factor_id,
                col_idx=None,
                stored=False,
                skipped_reason=f"delivery_check_failed:{','.join(delivery_reasons)}",
                metrics=result.metrics,
                similarity=result.similarity,
                extra=result.extra,
            )

        payload: dict[str, Any] = {
            "ok": result.stored,
            "stored": result.stored,
            "factor_id": factor_id,
            "factor_name": name,
            "comment": comment.strip(),
            "eval_range": {"start": ctx.train_start, "end": ctx.val_end},
            "metrics": result.metrics,
            "delivery_check": {
                "profile": self.admission_profile,
                "passed": delivery_ok,
                "fail_reasons": delivery_reasons,
            },
            "similarity": result.similarity,
            "skipped_reason": result.skipped_reason,
            "rolled_back": rolled_back,
        }
        if aligned_gate is not None:
            payload["alphamining_gate"] = aligned_gate
        if realign_info and realign_info.get("realigned"):
            payload["panel_realigned"] = realign_info

        if result.stored:
            policy = IngestPolicy.from_context(ctx, max_cs_corr=self.max_cs_corr, similar_top_k=self.similar_top_k)
            reg_path, dsl_path = upsert_mining_registry(
                self.registry_path,
                factor_id=factor_id,
                name=name,
                comment=comment.strip(),
                expr=expr,
                expr_dir=self.expr_dir,
                repo_root=self.repo_root,
                policy=policy,
                metrics=result.metrics,
                similarity=result.similarity,
                ingest_status="stored",
                source="submit",
            )
            payload["registry_path"] = reg_path
            payload["dsl_path"] = dsl_path
            payload["factorlib_path"] = str(self.factorlib_path)
        elif result.skipped_reason:
            payload["ok"] = False
            if result.skipped_reason.startswith("cs_corr"):
                payload["error_type"] = "DuplicateFactorError"
            elif result.skipped_reason == "already_exists":
                payload["error_type"] = "AlreadyExistsError"
            elif result.skipped_reason.startswith("delivery_check_failed"):
                payload["error_type"] = "DeliveryCheckError"
            else:
                payload["error_type"] = "IngestSkipped"
            payload["error"] = result.skipped_reason
        else:
            payload["ok"] = False
            payload["error_type"] = "IngestError"
            payload["error"] = "ingest_failed"

        return payload


def default_factorlib_path(repo_root: Path) -> Path:
    _ = repo_root  # 兼容旧签名；AlphaAgent 使用固定 artifacts 路径
    return DEFAULT_FACTORLIB_ROOT
