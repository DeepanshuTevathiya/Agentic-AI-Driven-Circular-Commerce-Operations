"""
Lead 2 Coordinator Adapter: Inventory Engine
============================================
Wraps the existing InventoryEngine to provide standardized INVENTORY_EVALUATION stage execution.
Implements dual temporal evaluation paths:
- Path A: Historical / Backtest Evaluation (Parquet snapshot, time-isolated from future DB orders).
- Path B: Operational Inventory Evaluation (authoritative SQLite ledger, batch-level expiry segregation).
"""

from typing import Any, Dict, List, Optional, Tuple
from datetime import date as dt_date
import logging

from ..schemas import CoordinatorStage, TaskContext
from ..registry import CoordinatorAgent, TaskDelegationError
from ...inventory.engine import InventoryEngine
from ...common.schemas import DailyAgentInput, InventoryBatch, InventoryPosition
from ...common.config import Lead2Config, get_default_config

logger = logging.getLogger(__name__)


class InventoryEngineAdapter:
    """
    Adapter wrapping InventoryEngine for CoordinatorStage.INVENTORY_EVALUATION.
    Calculates dynamic safety stock, reorder point, target stock, and evaluates multi-factor risk.
    """

    def __init__(
        self,
        engine: Optional[InventoryEngine] = None,
        config: Optional[Lead2Config] = None,
        fulfilment_service: Optional[Any] = None,
        inventory_repository: Optional[Any] = None,
    ) -> None:
        self.config = config or get_default_config()
        self.engine = engine or InventoryEngine(self.config)
        self.fulfilment_service = fulfilment_service
        self.inventory_repository = inventory_repository
        if self.inventory_repository is None and self.fulfilment_service is not None:
            self.inventory_repository = getattr(self.fulfilment_service, "inventory_repository", None)

    @property
    def agent_id(self) -> str:
        return "inventory_engine_adapter"

    @property
    def agent_name(self) -> str:
        return "Inventory Engine Adapter"

    @property
    def handled_stages(self) -> Tuple[CoordinatorStage, ...]:
        return (CoordinatorStage.INVENTORY_EVALUATION,)

    def can_handle(self, task: TaskContext) -> bool:
        return task.stage == CoordinatorStage.INVENTORY_EVALUATION

    def validate_task_input(self, task: TaskContext) -> bool:
        """Validates that daily_agent_input or necessary node parameters are present."""
        payload = task.input_payload
        if "daily_agent_input" not in payload and "forecast" not in payload:
            raise ValueError(
                f"Task '{task.task_id}' missing 'daily_agent_input' in input payload."
            )
        return True

    def execute_task(self, task: TaskContext) -> Dict[str, Any]:
        """
        Executes deterministic inventory calculation and risk assessment for a single node.
        Dispatches cleanly between Historical/Backtest Evaluation and Operational Evaluation.
        """
        payload = task.input_payload

        # Reconstruct DailyAgentInput
        if "daily_agent_input" in payload:
            raw_inp = payload["daily_agent_input"]
            daily_input = DailyAgentInput.model_validate(raw_inp) if isinstance(raw_inp, dict) else raw_inp
        else:
            daily_input = DailyAgentInput.model_validate(payload)

        store_id = daily_input.store_id
        sku_id = daily_input.sku_id
        op_date = daily_input.date

        # Determine evaluation path: Historical / Backtest vs Operational
        eval_mode = payload.get("evaluation_mode") or payload.get("evaluation_type")
        if eval_mode is not None:
            eval_mode = str(eval_mode).lower().strip()

        if eval_mode in ("historical", "backtest"):
            is_historical = True
        elif eval_mode == "operational":
            is_historical = False
        else:
            # Temporal Context Rule:
            # The historical Parquet dataset spans up to 2024-12-31.
            # Dates on or before 2024-12-31 default to historical backtest context.
            # Dates after 2024-12-31 (e.g. 2025, 2026+) default to operational context.
            is_historical = (op_date <= "2024-12-31")

        inv_pos: Optional[InventoryPosition] = None
        batches: Optional[List[InventoryBatch]] = None
        inventory_source: str = "UNKNOWN"
        physical_on_hand: float = float(daily_input.inventory.on_hand_stock)
        sellable_on_hand: float = float(daily_input.inventory.on_hand_stock)
        expired_on_hand: float = 0.0
        operational_warning: Optional[str] = None

        # ---------------------------------------------------------------------
        # PATH A: Historical / Backtest Evaluation
        # ---------------------------------------------------------------------
        if is_historical:
            inventory_source = "HISTORICAL_SNAPSHOT"
            physical_on_hand = float(daily_input.inventory.on_hand_stock)
            sellable_on_hand = float(daily_input.inventory.on_hand_stock)
            expired_on_hand = 0.0

            if "inventory_position" in payload and payload["inventory_position"]:
                raw_pos = payload["inventory_position"]
                inv_pos = InventoryPosition.model_validate(raw_pos) if isinstance(raw_pos, dict) else raw_pos
                inventory_source = "HISTORICAL_OVERRIDE"
            elif self.fulfilment_service is not None and hasattr(self.fulfilment_service, "repository"):
                try:
                    # Query ONLY confirmed orders created on or before operating_date
                    pipeline_qty = self.fulfilment_service.repository.get_confirmed_pipeline_quantity(
                        store_id=store_id,
                        sku_id=sku_id,
                        as_of_date=op_date,
                    )
                    if pipeline_qty is not None and pipeline_qty > 0.0:
                        inv_pos = InventoryPosition(
                            on_hand_stock=daily_input.inventory.on_hand_stock,
                            on_order_stock=float(pipeline_qty),
                            reserved_stock=0.0,
                        )
                except Exception as query_exc:
                    logger.warning(
                        f"Historical inbound pipeline inquiry failed for {store_id}:{sku_id} as of {op_date}: {query_exc}. "
                        "Preserving pipeline uncertainty (assumed_zero_pipeline = True)."
                    )

            if "batches" in payload and payload["batches"]:
                raw_batches = payload["batches"]
                batches = [
                    InventoryBatch.model_validate(b) if isinstance(b, dict) else b
                    for b in raw_batches
                ]

        # ---------------------------------------------------------------------
        # PATH B: Operational Inventory Evaluation
        # ---------------------------------------------------------------------
        else:
            if "inventory_position" in payload and payload["inventory_position"]:
                raw_pos = payload["inventory_position"]
                inv_pos = InventoryPosition.model_validate(raw_pos) if isinstance(raw_pos, dict) else raw_pos
                inventory_source = "OPERATIONAL_EXPLICIT_OVERRIDE"
                sellable_on_hand = inv_pos.on_hand_stock
                physical_on_hand = inv_pos.on_hand_stock
                expired_on_hand = 0.0
                if "batches" in payload and payload["batches"]:
                    batches = [
                        InventoryBatch.model_validate(b) if isinstance(b, dict) else b
                        for b in payload["batches"]
                    ]
            elif self.inventory_repository is not None:
                try:
                    # 1. Query batch-level balances as of operating_date
                    batch_balances = self.inventory_repository.get_batch_balances(
                        store_id=store_id,
                        sku_id=sku_id,
                        as_of_date=op_date,
                    )

                    # Also inspect store-level ledger aggregates
                    store_balances = self.inventory_repository.get_store_balances(
                        store_id=store_id,
                        as_of_date=op_date,
                    )
                    matching_store_bal = next((sb for sb in store_balances if sb.sku_id == sku_id), None)

                    if batch_balances:
                        inventory_source = "OPERATIONAL_LEDGER"
                        physical_on_hand = sum(b.on_hand_quantity for b in batch_balances)

                        # Segregate sellable (non-expired) from expired batches
                        valid_sellable_batches = [
                            b for b in batch_balances if not b.is_expired and b.on_hand_quantity > 1e-4
                        ]
                        expired_batches = [
                            b for b in batch_balances if b.is_expired
                        ]

                        sellable_on_hand = sum(b.on_hand_quantity for b in valid_sellable_batches)
                        expired_on_hand = sum(b.on_hand_quantity for b in expired_batches)

                        # Convert only sellable batches to core InventoryBatch objects with shelf life as of op_date
                        batches = [
                            b.to_inventory_batch(as_of_date=op_date)
                            for b in valid_sellable_batches
                        ]

                        # Inbound pipeline inquiry as of operating_date
                        pipeline_qty = 0.0
                        has_verified_pipeline = False
                        if self.fulfilment_service is not None and hasattr(self.fulfilment_service, "repository"):
                            try:
                                res_pipeline = self.fulfilment_service.repository.get_confirmed_pipeline_quantity(
                                    store_id=store_id,
                                    sku_id=sku_id,
                                    as_of_date=op_date,
                                )
                                if res_pipeline is not None and res_pipeline > 0.0:
                                    pipeline_qty = float(res_pipeline)
                                    has_verified_pipeline = True
                            except Exception as p_exc:
                                logger.warning(f"Inbound pipeline inquiry failed for {store_id}:{sku_id}: {p_exc}")

                        # Construct InventoryPosition using authoritative SELLABLE on-hand stock
                        if has_verified_pipeline:
                            inv_pos = InventoryPosition(
                                on_hand_stock=sellable_on_hand,
                                on_order_stock=pipeline_qty,
                                reserved_stock=0.0,
                            )
                        else:
                            # Construct with only on_hand_stock set to preserve assumed_zero_pipeline = True
                            inv_pos = InventoryPosition(
                                on_hand_stock=sellable_on_hand,
                            )

                    elif matching_store_bal is not None and matching_store_bal.on_hand_stock > 1e-4:
                        inventory_source = "OPERATIONAL_LEDGER_UNBATCHED"
                        physical_on_hand = matching_store_bal.on_hand_stock
                        sellable_on_hand = (
                            matching_store_bal.sellable_on_hand_stock
                            if matching_store_bal.sellable_on_hand_stock is not None
                            else physical_on_hand
                        )
                        expired_on_hand = matching_store_bal.expired_stock or 0.0
                        batches = None
                        inv_pos = InventoryPosition(
                            on_hand_stock=sellable_on_hand,
                        )

                    else:
                        # Operational ledger has NO verified records for this store/SKU
                        inventory_source = "OPERATIONAL_FALLBACK_UNVERIFIED"
                        operational_warning = (
                            f"Operational inventory ledger has no verified stock or batch records for store '{store_id}' and SKU '{sku_id}' as of {op_date}. "
                            f"Using unverified fallback Opening_Stock ({daily_input.inventory.on_hand_stock}) with assumed_zero_pipeline = True."
                        )
                        logger.warning(operational_warning)
                        physical_on_hand = float(daily_input.inventory.on_hand_stock)
                        sellable_on_hand = physical_on_hand
                        expired_on_hand = 0.0
                        inv_pos = None  # Preserves assumed_zero_pipeline = True
                        batches = None

                except Exception as repo_exc:
                    operational_warning = f"Operational repository inquiry failed for {store_id}:{sku_id}: {repo_exc}."
                    logger.error(operational_warning)
                    inventory_source = "OPERATIONAL_FALLBACK_ERROR"
                    physical_on_hand = float(daily_input.inventory.on_hand_stock)
                    sellable_on_hand = physical_on_hand
                    expired_on_hand = 0.0
                    inv_pos = None
                    batches = None
            else:
                inventory_source = "OPERATIONAL_FALLBACK_UNCONFIGURED"
                operational_warning = "Operational inventory repository not configured; falling back to unverified Opening_Stock."
                logger.warning(operational_warning)
                physical_on_hand = float(daily_input.inventory.on_hand_stock)
                sellable_on_hand = physical_on_hand
                expired_on_hand = 0.0
                inv_pos = None
                batches = None

        z_score = payload.get("z_score")

        try:
            calc_result, risk_assessment = self.engine.calculate_and_assess_risk(
                daily_input=daily_input,
                inventory_position=inv_pos,
                batches=batches,
                z_score=z_score,
            )
            return {
                "store_id": daily_input.store_id,
                "sku_id": daily_input.sku_id,
                "date": daily_input.date,
                "calculation_result": calc_result.model_dump(),
                "risk_assessment": risk_assessment.model_dump(),
                "reorder_triggered": calc_result.reorder_triggered,
                "suggested_replenishment_qty": calc_result.suggested_replenishment_qty,
                "inventory_source": inventory_source,
                "physical_on_hand": physical_on_hand,
                "sellable_on_hand": sellable_on_hand,
                "expired_on_hand": expired_on_hand,
                "operational_warning": operational_warning,
            }
        except Exception as exc:
            raise TaskDelegationError(
                f"InventoryEngine calculation failed for task '{task.task_id}': {exc}"
            ) from exc


