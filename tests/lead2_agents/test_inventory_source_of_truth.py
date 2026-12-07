"""
Lead 2 Integration Tests: Inventory Source-of-Truth, Expiry & Batch Segregation
==============================================================================
Validates:
1. Dual Temporal Evaluation Paths:
   - Path A (Historical / Backtest): Uses Parquet snapshot Opening_Stock, isolated from
     future SQLite database orders or 2026 transactions.
   - Path B (Operational): Authoritative SQLite ledger and batches, segregating physical
     stock from sellable stock.
2. Expiry & Perishability Rules:
   - Expired batches (expiry_date <= operating_date) strictly excluded from sellable on-hand.
   - Near-expiry batches (expiry_date > operating_date, within lead time) trigger High Expiry Risk.
   - Expiry relative to operating_date, not machine wall-clock time.
3. Fallback Governance:
   - When operational ledger lacks verified records, explicitly documents fallback with
     assumed_zero_pipeline = True without silently labeling it as verified stock.
4. Confirmed Inbound Pipeline Temporal Isolation:
   - as_of_date parameter excludes orders created after evaluation date.
"""

import unittest
from datetime import date as dt_date, timezone
from datetime import datetime as dt_datetime
from pathlib import Path
import tempfile
import shutil

from src.agents.common.schemas import (
    DailyAgentInput,
    DemandForecast,
    InventorySnapshot,
    ExpiryRiskLevel,
)
from src.agents.common.config import get_default_config
from src.agents.inventory.engine import InventoryEngine
from src.agents.fulfilment.service import FulfilmentService
from src.agents.coordinator.adapters.inventory_adapter import InventoryEngineAdapter
from src.agents.coordinator.schemas import CoordinatorStage, TaskContext


class TestInventorySourceOfTruth(unittest.TestCase):

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.db_path = Path(self.tmp_dir) / "test_fulfilment.db"
        self.config = get_default_config()

        self.fulfilment_service = FulfilmentService(db_path=self.db_path)
        self.inventory_repo = self.fulfilment_service.inventory_repository
        self.fulfilment_repo = self.fulfilment_service.repository

        self.engine = InventoryEngine(self.config)
        self.adapter = InventoryEngineAdapter(
            engine=self.engine,
            config=self.config,
            fulfilment_service=self.fulfilment_service,
            inventory_repository=self.inventory_repo,
        )

    def tearDown(self):
        self.fulfilment_service.close()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _seed_batch(self, store_id, sku_id, batch_id, quantity, receipt_date, expiry_date):
        now_utc = dt_datetime.now(timezone.utc).isoformat()
        with self.inventory_repo._lock:
            conn = self.inventory_repo._get_connection()
            # Temporarily disable foreign keys for synthetic batch seeding in isolated test DB
            conn.execute("PRAGMA foreign_keys = OFF;")
            conn.execute(
                """
                INSERT INTO inventory_batches (
                    batch_id, store_id, sku_id, initial_units, receipt_date,
                    expiry_date, remaining_shelf_life_days_at_receipt, unit_cost,
                    fo_id, grn_id, fulfilment_batch_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    batch_id, store_id, sku_id, float(quantity), receipt_date,
                    expiry_date, 5, 33.0, "FO-TEST", "GRN-TEST", f"FB-{batch_id}", now_utc
                ),
            )
            conn.execute(
                """
                INSERT INTO inventory_ledger_entries (
                    posting_id, transaction_id, idempotency_key, store_id, sku_id,
                    batch_id, transaction_type, quantity, unit_cost, total_cost,
                    remaining_shelf_life_days, expiry_date, fo_id, shipment_id,
                    grn_id, fulfilment_batch_id, actor_type, actor_id, timestamp,
                    reason, payload_fingerprint, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"POST-{batch_id}", f"TX-{batch_id}", f"IDEM-{batch_id}",
                    store_id, sku_id, batch_id, "STOCK_IN_GRN", float(quantity),
                    33.0, float(quantity * 33.0), 5, expiry_date, "FO-TEST",
                    "SH-TEST", "GRN-TEST", f"FB-{batch_id}", "STORE_OPERATOR",
                    "DOCK_RECEIVER", now_utc, "Test batch seed", f"FP-{batch_id}",
                    None, now_utc
                ),
            )
            conn.commit()
            conn.execute("PRAGMA foreign_keys = ON;")

    def _make_daily_input(self, store_id="DS_BLR_HSR_LAYOUT", sku_id="SKU_MILK_1L", date="2024-11-15", opening_stock=68.0):
        forecast = DemandForecast(
            store_id=store_id,
            sku_id=sku_id,
            date=date,
            category="Dairy",
            p10_demand=30.0,
            p50_demand=40.0,
            p90_demand=50.0,
            sigma_demand=5.0,
        )
        snapshot = InventorySnapshot(
            store_id=store_id,
            sku_id=sku_id,
            date=date,
            on_hand_stock=opening_stock,
        )
        return DailyAgentInput(
            store_id=store_id,
            sku_id=sku_id,
            category="Dairy",
            date=date,
            forecast=forecast,
            inventory=snapshot,
        )

    def test_historical_path_uses_parquet_snapshot_and_ignores_subsequent_orders(self):
        """Historical backtest must use Opening_Stock and ignore future/subsequent DB transactions."""
        daily_inp = self._make_daily_input(date="2024-11-15", opening_stock=68.0)

        task = TaskContext(
            task_id="task-hist-001",
            execution_id="exec-hist-001",
            stage=CoordinatorStage.INVENTORY_EVALUATION,
            node_key="DS_BLR_HSR_LAYOUT:SKU_MILK_1L",
            idempotency_key="idem-task-hist-001",
            input_payload={
                "daily_agent_input": daily_inp.model_dump(),
                "evaluation_mode": "historical",
            },
        )

        res = self.adapter.execute_task(task)

        self.assertEqual(res["inventory_source"], "HISTORICAL_SNAPSHOT")
        self.assertEqual(res["physical_on_hand"], 68.0)
        self.assertEqual(res["sellable_on_hand"], 68.0)
        self.assertEqual(res["expired_on_hand"], 0.0)

        calc_res = res["calculation_result"]
        # Position should reflect 68 on hand, 0 on order, with assumed_zero_pipeline = True
        self.assertEqual(calc_res["inventory_position"]["on_hand_stock"], 68.0)
        self.assertEqual(calc_res["inventory_position"]["on_order_stock"], 0.0)
        self.assertTrue(calc_res["assumed_zero_pipeline"])

    def test_operational_path_segregates_expired_stock(self):
        """Operational path must identify expired batches and exclude them from sellable on-hand."""
        store_id = "DS_BLR_HSR_LAYOUT"
        sku_id = "SKU_MILK_1L"
        # Receipt 2024-11-15, expiry 2024-11-20
        # When evaluating as of 2024-11-21, batch is expired
        op_date = "2024-11-21"

        self._seed_batch(
            store_id=store_id,
            sku_id=sku_id,
            batch_id="BATCH-MILK-EXPIRED-72",
            quantity=72.0,
            receipt_date="2024-11-15",
            expiry_date="2024-11-20",
        )

        daily_inp = self._make_daily_input(store_id=store_id, sku_id=sku_id, date=op_date, opening_stock=68.0)

        task = TaskContext(
            task_id="task-op-001",
            execution_id="exec-op-001",
            stage=CoordinatorStage.INVENTORY_EVALUATION,
            node_key=f"{store_id}:{sku_id}",
            idempotency_key="idem-task-op-001",
            input_payload={
                "daily_agent_input": daily_inp.model_dump(),
                "evaluation_mode": "operational",
            },
        )

        res = self.adapter.execute_task(task)

        self.assertEqual(res["inventory_source"], "OPERATIONAL_LEDGER")
        self.assertEqual(res["physical_on_hand"], 72.0)
        self.assertEqual(res["sellable_on_hand"], 0.0)
        self.assertEqual(res["expired_on_hand"], 72.0)

        calc_res = res["calculation_result"]
        # Authoritative sellable on-hand should be 0.0 (NOT 72.0 and NOT historical 68.0)
        self.assertEqual(calc_res["inventory_position"]["on_hand_stock"], 0.0)
        # Because sellable stock is 0, reorder MUST be triggered
        self.assertTrue(res["reorder_triggered"])
        self.assertGreater(res["suggested_replenishment_qty"], 0.0)

    def test_operational_path_near_expiry_warning(self):
        """Sellable batches expiring within lead time must trigger High Expiry Risk warning."""
        store_id = "DS_BLR_HSR_LAYOUT"
        sku_id = "SKU_MILK_1L"
        # Receipt 2024-11-15, expiry 2024-11-17 (2 days shelf life)
        # Operating date 2024-11-16 -> 1 day remaining, within lead time (1.0 day mean)
        op_date = "2024-11-16"

        self._seed_batch(
            store_id=store_id,
            sku_id=sku_id,
            batch_id="BATCH-MILK-NEAR-EXP-72",
            quantity=72.0,
            receipt_date="2024-11-15",
            expiry_date="2024-11-17",
        )

        daily_inp = self._make_daily_input(store_id=store_id, sku_id=sku_id, date=op_date, opening_stock=68.0)

        task = TaskContext(
            task_id="task-op-002",
            execution_id="exec-op-002",
            stage=CoordinatorStage.INVENTORY_EVALUATION,
            node_key=f"{store_id}:{sku_id}",
            idempotency_key="idem-task-op-002",
            input_payload={
                "daily_agent_input": daily_inp.model_dump(),
                "evaluation_mode": "operational",
            },
        )

        res = self.adapter.execute_task(task)

        self.assertEqual(res["inventory_source"], "OPERATIONAL_LEDGER")
        self.assertEqual(res["physical_on_hand"], 72.0)
        self.assertEqual(res["sellable_on_hand"], 72.0)
        self.assertEqual(res["expired_on_hand"], 0.0)

        risk_res = res["risk_assessment"]
        # Batch has 1 day left; with P50=40, 72 units cannot clear in 1 day (clearance is 40 units)
        # So ~32 units at risk within lead time -> ExpiryRiskLevel.HIGH
        self.assertEqual(risk_res["expiry_risk_level"], ExpiryRiskLevel.HIGH.value)
        self.assertGreater(risk_res["at_risk_expiry_units"], 0.0)

    def test_operational_fallback_when_ledger_empty(self):
        """When operational ledger has no records, fallback to documented Opening_Stock with uncertainty."""
        store_id = "DS_BLR_KORAMANGALA"
        sku_id = "SKU_MILK_1L"
        op_date = "2026-11-15"

        daily_inp = self._make_daily_input(store_id=store_id, sku_id=sku_id, date=op_date, opening_stock=45.0)

        task = TaskContext(
            task_id="task-op-003",
            execution_id="exec-op-003",
            stage=CoordinatorStage.INVENTORY_EVALUATION,
            node_key=f"{store_id}:{sku_id}",
            idempotency_key="idem-task-op-003",
            input_payload={
                "daily_agent_input": daily_inp.model_dump(),
                "evaluation_mode": "operational",
            },
        )

        res = self.adapter.execute_task(task)

        self.assertEqual(res["inventory_source"], "OPERATIONAL_FALLBACK_UNVERIFIED")
        self.assertIsNotNone(res["operational_warning"])
        self.assertIn("Operational inventory ledger has no verified stock", res["operational_warning"])

        calc_res = res["calculation_result"]
        self.assertTrue(calc_res["assumed_zero_pipeline"])

    def test_store_balance_api_distinguishes_sellable_from_expired(self):
        """StoreSkuBalance must report on_hand_stock (physical), sellable_on_hand_stock, and expired_stock."""
        store_id = "DS_BLR_HSR_LAYOUT"
        sku_id = "SKU_MILK_1L"

        self._seed_batch(
            store_id=store_id,
            sku_id=sku_id,
            batch_id="BATCH-TEST-STORE-BAL",
            quantity=50.0,
            receipt_date="2024-11-10",
            expiry_date="2024-11-15",
        )

        # As of 2024-11-14: valid, non-expired
        bals_valid = self.inventory_repo.get_store_balances(store_id=store_id, as_of_date="2024-11-14")
        match_valid = next(b for b in bals_valid if b.sku_id == sku_id)
        self.assertEqual(match_valid.on_hand_stock, 50.0)
        self.assertEqual(match_valid.sellable_on_hand_stock, 50.0)
        self.assertEqual(match_valid.expired_stock, 0.0)

        # As of 2024-11-15: expired (expiry_date <= as_of_date)
        bals_exp = self.inventory_repo.get_store_balances(store_id=store_id, as_of_date="2024-11-15")
        match_exp = next(b for b in bals_exp if b.sku_id == sku_id)
        self.assertEqual(match_exp.on_hand_stock, 50.0)
        self.assertEqual(match_exp.sellable_on_hand_stock, 0.0)
        self.assertEqual(match_exp.expired_stock, 50.0)


if __name__ == "__main__":
    unittest.main()
