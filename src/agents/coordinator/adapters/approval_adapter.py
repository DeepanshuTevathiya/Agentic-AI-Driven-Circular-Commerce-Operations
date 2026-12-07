"""
Lead 2 Coordinator Adapter: Purchase Order Approval Workflow
============================================================
Enforces strict Phase 4 human approval governance at CoordinatorStage.HUMAN_APPROVAL_GATE.
"""

from typing import Any, Dict, List, Optional, Tuple

from ..schemas import CoordinatorStage, TaskContext
from ..registry import CoordinatorAgent, TaskDelegationError
from ...procurement.schemas import PurchaseOrder, PurchaseOrderStatus
from ...procurement.approval import (
    ApprovalGovernanceError,
    InvalidStatusTransitionError,
    approve_purchase_order,
    evaluate_escalation_policies,
    reject_purchase_order,
)
from ...common.config import Lead2Config, get_default_config


class ApprovalWorkflowAdapter:
    """
    Adapter enforcing mandatory human approval governance for CoordinatorStage.HUMAN_APPROVAL_GATE.

    CRITICAL GOVERNANCE INVARIANTS:
    1. The coordinator CANNOT approve PurchaseOrders automatically.
    2. In the absence of explicit human operator credentials ('approved_by' and 'approval_timestamp'),
       the adapter records the task as SUSPENDED awaiting human signoff.
    3. When authorized human review credentials are supplied, it delegates exclusively
       to approve_purchase_order() or reject_purchase_order().
    """

    def __init__(self, config: Optional[Lead2Config] = None) -> None:
        self.config = config or get_default_config()

    @property
    def agent_id(self) -> str:
        return "approval_workflow_adapter"

    @property
    def agent_name(self) -> str:
        return "Purchase Order Approval Workflow Adapter"

    @property
    def handled_stages(self) -> Tuple[CoordinatorStage, ...]:
        return (CoordinatorStage.HUMAN_APPROVAL_GATE,)

    def can_handle(self, task: TaskContext) -> bool:
        return task.stage == CoordinatorStage.HUMAN_APPROVAL_GATE

    def validate_task_input(self, task: TaskContext) -> bool:
        """Validates that a purchase_order is provided in input payload."""
        payload = task.input_payload
        if "purchase_order" not in payload and "purchase_orders" not in payload:
            raise ValueError(
                f"Task '{task.task_id}' missing 'purchase_order' in input payload."
            )
        return True

    def execute_task(self, task: TaskContext) -> Dict[str, Any]:
        """
        Executes approval review.
        - If human approval credentials are provided: approves the PO(s).
        - If rejection credentials are provided: rejects the PO(s).
        - If no decision credentials provided: evaluates escalation policies and suspends.
        Supports both single PurchaseOrder payloads and multi-PO batches per store.
        """
        payload = task.input_payload

        # Gather all purchase orders
        raw_pos = payload.get("purchase_orders")
        if not raw_pos:
            single = payload.get("purchase_order")
            raw_pos = [single] if single else []

        decisions_by_po = payload.get("human_decisions_by_po", {})
        approved_by = payload.get("approved_by")
        approval_timestamp = payload.get("approval_timestamp")
        approval_reason = payload.get("approval_reason")

        rejected_by = payload.get("rejected_by")
        rejection_timestamp = payload.get("rejection_timestamp")
        rejection_reason = payload.get("rejection_reason")

        try:
            # Multi-PO processing if multiple POs or explicit decision dictionary provided
            if len(raw_pos) > 1 or decisions_by_po:
                approved_pos: List[PurchaseOrder] = []
                rejected_pos: List[PurchaseOrder] = []
                pending_pos: List[PurchaseOrder] = []

                for raw_p in raw_pos:
                    p = PurchaseOrder.model_validate(raw_p) if isinstance(raw_p, dict) else raw_p
                    dec = decisions_by_po.get(p.po_id)
                    if dec:
                        if dec.get("action") == "APPROVED":
                            app_p = approve_purchase_order(
                                po=p,
                                approved_by=dec.get("approved_by"),
                                approval_timestamp=dec.get("approval_timestamp"),
                                approval_reason=dec.get("approval_reason"),
                            )
                            approved_pos.append(app_p)
                        elif dec.get("action") == "REJECTED":
                            rej_p = reject_purchase_order(
                                po=p,
                                rejected_by=dec.get("rejected_by"),
                                rejection_timestamp=dec.get("rejection_timestamp"),
                                rejection_reason=dec.get("rejection_reason"),
                            )
                            rejected_pos.append(rej_p)
                        else:
                            pending_pos.append(p)
                    elif approved_by and approval_timestamp:
                        app_p = approve_purchase_order(
                            po=p,
                            approved_by=approved_by,
                            approval_timestamp=approval_timestamp,
                            approval_reason=approval_reason,
                        )
                        approved_pos.append(app_p)
                    elif rejected_by and rejection_timestamp and rejection_reason:
                        rej_p = reject_purchase_order(
                            po=p,
                            rejected_by=rejected_by,
                            rejection_timestamp=rejection_timestamp,
                            rejection_reason=rejection_reason,
                        )
                        rejected_pos.append(rej_p)
                    else:
                        pending_pos.append(p)

                if approved_pos:
                    return {
                        "action": "APPROVED",
                        "status": "APPROVED",
                        "po_id": approved_pos[0].po_id,
                        "approved_by": approved_pos[0].approved_by,
                        "approval_timestamp": approved_pos[0].approval_timestamp,
                        "purchase_order": approved_pos[0].model_dump(),
                        "approved_pos": [p.model_dump() for p in approved_pos],
                        "approved_po_ids": [p.po_id for p in approved_pos],
                        "rejected_pos": [p.model_dump() for p in rejected_pos],
                        "rejected_po_ids": [p.po_id for p in rejected_pos],
                    }
                elif rejected_pos and not pending_pos:
                    return {
                        "action": "REJECTED",
                        "status": "REJECTED",
                        "po_id": rejected_pos[0].po_id,
                        "rejected_by": rejected_pos[0].rejected_by,
                        "rejection_timestamp": rejected_pos[0].rejection_timestamp,
                        "rejection_reason": rejected_pos[0].rejection_reason,
                        "purchase_order": rejected_pos[0].model_dump(),
                        "rejected_pos": [p.model_dump() for p in rejected_pos],
                        "rejected_po_ids": [p.po_id for p in rejected_pos],
                    }
                else:
                    first_po = pending_pos[0] if pending_pos else (raw_pos[0] if isinstance(raw_pos[0], PurchaseOrder) else PurchaseOrder.model_validate(raw_pos[0]))
                    requires_esc, esc_reasons = evaluate_escalation_policies(first_po, self.config)
                    return {
                        "action": "SUSPENDED",
                        "status": "SUSPENDED",
                        "action_required": "HUMAN_APPROVAL_REQUIRED",
                        "po_id": first_po.po_id,
                        "current_status": first_po.status.value,
                        "requires_escalation": requires_esc,
                        "escalation_reasons": esc_reasons,
                        "total_order_cost": sum(p.total_order_cost for p in pending_pos) if pending_pos else first_po.total_order_cost,
                        "total_order_qty": sum(p.total_order_qty for p in pending_pos) if pending_pos else first_po.total_order_qty,
                        "purchase_order": first_po.model_dump(),
                    }

            # Single PO fallback
            po = PurchaseOrder.model_validate(raw_pos[0]) if isinstance(raw_pos[0], dict) else raw_pos[0]

            # 1. Approval Decision Path
            if approved_by and approval_timestamp:
                approved_po = approve_purchase_order(
                    po=po,
                    approved_by=approved_by,
                    approval_timestamp=approval_timestamp,
                    approval_reason=approval_reason,
                )
                return {
                    "action": "APPROVED",
                    "status": "APPROVED",
                    "po_id": approved_po.po_id,
                    "approved_by": approved_po.approved_by,
                    "approval_timestamp": approved_po.approval_timestamp,
                    "purchase_order": approved_po.model_dump(),
                    "approved_pos": [approved_po.model_dump()],
                    "approved_po_ids": [approved_po.po_id],
                }

            # 2. Rejection Decision Path
            if rejected_by and rejection_timestamp and rejection_reason:
                rejected_po = reject_purchase_order(
                    po=po,
                    rejected_by=rejected_by,
                    rejection_timestamp=rejection_timestamp,
                    rejection_reason=rejection_reason,
                )
                return {
                    "action": "REJECTED",
                    "status": "REJECTED",
                    "po_id": rejected_po.po_id,
                    "rejected_by": rejected_po.rejected_by,
                    "rejection_timestamp": rejected_po.rejection_timestamp,
                    "rejection_reason": rejected_po.rejection_reason,
                    "purchase_order": rejected_po.model_dump(),
                    "rejected_pos": [rejected_po.model_dump()],
                    "rejected_po_ids": [rejected_po.po_id],
                }

            # 3. Automated Check / Suspension Path (Mandatory Human Signoff Required)
            requires_esc, esc_reasons = evaluate_escalation_policies(po, self.config)
            return {
                "action": "SUSPENDED",
                "status": "SUSPENDED",
                "action_required": "HUMAN_APPROVAL_REQUIRED",
                "po_id": po.po_id,
                "current_status": po.status.value,
                "requires_escalation": requires_esc,
                "escalation_reasons": esc_reasons,
                "total_order_cost": po.total_order_cost,
                "total_order_qty": po.total_order_qty,
                "purchase_order": po.model_dump(),
            }

        except (ApprovalGovernanceError, InvalidStatusTransitionError) as gov_err:
            raise TaskDelegationError(
                f"Approval governance failure for task '{task.task_id}': {gov_err}"
            ) from gov_err
        except Exception as exc:
            raise TaskDelegationError(
                f"Unexpected approval workflow error for task '{task.task_id}': {exc}"
            ) from exc

