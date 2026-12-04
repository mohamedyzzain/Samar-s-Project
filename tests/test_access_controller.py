"""Tests for AccessStrategy implementations and GateController orchestration."""

from __future__ import annotations

from src.core.access_strategy import (
    EmergencyPriorityStrategy,
    ResidentVerificationStrategy,
    VisitorPassStrategy,
)
from src.core.gate_controller import GateController
from src.database.repository import GateRepository


def test_strategies_and_controller_dispatch() -> None:
    with GateRepository(":memory:") as repo:
        repo.seed_dummy_data()
        repo.add_visitor("Delivery", "ف ق ك 555", "A-10", valid_hours=2.0)

        with GateController(repository=repo, max_fuzzy_distance=1) as ctrl:
            # 1. Emergency bypass
            d_em = ctrl.evaluate_perception(
                {"is_emergency": True, "plate_text": None, "confidence": 0.97}
            )
            assert d_em == {
                "action": "OPEN",
                "reason": "Emergency Vehicle Bypass",
                "plate": "EMERGENCY",
            }

            # 2. Exact resident
            d_res = ctrl.evaluate_perception(
                {"is_emergency": False, "plate_text": "أ ب ج 123", "confidence": 0.90}
            )
            assert d_res == {
                "action": "OPEN",
                "reason": "Authorized Resident",
                "plate": "ا ب ج ١٢٣",
            }

            # 3. Fuzzy resident (1-char OCR error)
            d_fuzzy = ctrl.evaluate_perception(
                {"is_emergency": False, "plate_text": "ا ب د ١٢٣", "confidence": 0.80}
            )
            assert d_fuzzy == {
                "action": "OPEN",
                "reason": "Authorized Resident (Fuzzy Match)",
                "plate": "ا ب ج ١٢٣",
            }

            # 4. Active visitor pass
            d_vis = ctrl.evaluate_perception(
                {"is_emergency": False, "plate_text": "ف ق ك ٥٥٥", "confidence": 0.88}
            )
            assert d_vis == {
                "action": "OPEN",
                "reason": "Authorized Visitor Pass",
                "plate": "ف ق ك ٥٥٥",
            }

            # 5. Unknown vehicle
            d_unk = ctrl.evaluate_perception(
                {"is_emergency": False, "plate_text": "ع غ ط ٩٩٩", "confidence": 0.85}
            )
            assert d_unk == {
                "action": "DENY",
                "reason": "Unknown/Visitor",
                "plate": "ع غ ط ٩٩٩",
            }

            # 6. Manual override
            d_man = ctrl.manual_override("OPEN", operator="Guard1", reason="VIP Guest")
            assert d_man["action"] == "OPEN"
            assert d_man["reason"] == "Manual Override (OPEN)"

        logs = repo.get_detailed_logs(limit=10)
        assert len(logs) == 6
        assert logs[0]["strategy"] == "ManualOverride"
        assert logs[1]["status"] == "Unknown/Visitor"
        assert logs[2]["strategy"] == "VisitorPassStrategy"


def test_standalone_strategies_preserve_contract() -> None:
    with GateRepository(":memory:") as repo:
        repo.seed_dummy_data()
        em = EmergencyPriorityStrategy()
        assert em.evaluate({"is_emergency": True}, repo)["action"] == "OPEN"
        assert em.evaluate({"is_emergency": False}, repo)["action"] == "DENY"

        res = ResidentVerificationStrategy()
        assert res.evaluate({"plate_text": None}, repo)["reason"] == "No Readable License Plate"
        assert res.evaluate({"plate_text": "ا ب ج ١٢٣"}, repo)["action"] == "OPEN"

        vis = VisitorPassStrategy()
        assert vis.evaluate({"plate_text": "ا ب ج ١٢٣"}, repo)["action"] == "DENY"
