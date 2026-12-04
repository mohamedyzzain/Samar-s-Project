"""Strategy Design Pattern definitions for SafeGate AI gate access decisions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal, Mapping, TypedDict

from src.database.repository import GateRepository
from src.perception.plate_utils import normalize_plate_text


class AccessDecision(TypedDict):
    """Structured decision payload returned by AccessStrategy evaluations."""

    action: Literal["OPEN", "DENY"]
    reason: str
    plate: str | None


class AccessStrategy(ABC):
    """Abstract base strategy for evaluating gate access requests."""

    @abstractmethod
    def evaluate(
        self,
        perception_data: Mapping[str, Any],
        repository: GateRepository,
    ) -> AccessDecision:
        """Evaluate perception output against policy/persistence and return a decision."""


class EmergencyPriorityStrategy(AccessStrategy):
    """Zero-latency bypass strategy that opens immediately for emergency vehicles."""

    def evaluate(
        self,
        perception_data: Mapping[str, Any],
        repository: GateRepository,
    ) -> AccessDecision:
        """Return OPEN immediately when is_emergency is True without OCR or DB lookup."""
        if bool(perception_data.get("is_emergency", False)):
            return {
                "action": "OPEN",
                "reason": "Emergency Vehicle Bypass",
                "plate": "EMERGENCY",
            }

        return {
            "action": "DENY",
            "reason": "Not an Emergency Vehicle",
            "plate": perception_data.get("plate_text"),
        }


class ResidentVerificationStrategy(AccessStrategy):
    """Verification strategy querying GateRepository for active resident plates."""

    def __init__(self, max_fuzzy_distance: int = 0) -> None:
        self.max_fuzzy_distance = max(0, int(max_fuzzy_distance))

    def check_resident(
        self,
        perception_data: Mapping[str, Any],
        repository: GateRepository,
    ) -> tuple[AccessDecision, dict[str, Any] | None]:
        """Evaluate resident match without writing to Access_Logs."""
        raw_plate = perception_data.get("plate_text")
        if raw_plate is None or not str(raw_plate).strip():
            return (
                {
                    "action": "DENY",
                    "reason": "No Readable License Plate",
                    "plate": None,
                },
                None,
            )

        plate_text = normalize_plate_text(str(raw_plate)) or str(raw_plate).strip()
        resident = repository.verify_resident(
            plate_text,
            max_fuzzy_distance=self.max_fuzzy_distance,
        )
        if resident is not None:
            reason = (
                "Authorized Resident (Fuzzy Match)"
                if resident["match_type"] == "fuzzy"
                else "Authorized Resident"
            )
            return (
                {
                    "action": "OPEN",
                    "reason": reason,
                    "plate": resident["plate_number"],
                },
                resident,
            )

        return (
            {
                "action": "DENY",
                "reason": "Unknown/Visitor",
                "plate": plate_text,
            },
            None,
        )

    def evaluate(
        self,
        perception_data: Mapping[str, Any],
        repository: GateRepository,
    ) -> AccessDecision:
        """Verify plate_text against Residents, log the attempt, and return OPEN or DENY."""
        raw_plate = perception_data.get("plate_text")
        if raw_plate is None or not str(raw_plate).strip():
            return {
                "action": "DENY",
                "reason": "No Readable License Plate",
                "plate": None,
            }

        plate_text = normalize_plate_text(str(raw_plate)) or str(raw_plate).strip()
        is_allowed = repository.check_and_log_vehicle(
            plate_text,
            max_fuzzy_distance=self.max_fuzzy_distance,
        )
        if is_allowed:
            resident = repository.verify_resident(
                plate_text,
                max_fuzzy_distance=self.max_fuzzy_distance,
            )
            reason = (
                "Authorized Resident (Fuzzy Match)"
                if resident is not None and resident["match_type"] == "fuzzy"
                else "Authorized Resident"
            )
            resolved_plate = resident["plate_number"] if resident is not None else plate_text
            return {
                "action": "OPEN",
                "reason": reason,
                "plate": resolved_plate,
            }

        return {
            "action": "DENY",
            "reason": "Unknown/Visitor",
            "plate": plate_text,
        }


class VisitorPassStrategy(AccessStrategy):
    """Verification strategy checking active, non-expired temporary visitor passes."""

    def check_visitor(
        self,
        perception_data: Mapping[str, Any],
        repository: GateRepository,
    ) -> tuple[AccessDecision, dict[str, Any] | None]:
        """Evaluate visitor pass without writing to Access_Logs."""
        raw_plate = perception_data.get("plate_text")
        if raw_plate is None or not str(raw_plate).strip():
            return (
                {
                    "action": "DENY",
                    "reason": "No Readable License Plate",
                    "plate": None,
                },
                None,
            )

        plate_text = normalize_plate_text(str(raw_plate)) or str(raw_plate).strip()
        visitor = repository.verify_visitor(plate_text)
        if visitor is not None:
            return (
                {
                    "action": "OPEN",
                    "reason": "Authorized Visitor Pass",
                    "plate": visitor["plate_number"],
                },
                visitor,
            )

        return (
            {
                "action": "DENY",
                "reason": "Unknown/Visitor",
                "plate": plate_text,
            },
            None,
        )

    def evaluate(
        self,
        perception_data: Mapping[str, Any],
        repository: GateRepository,
    ) -> AccessDecision:
        """Verify temporary visitor pass and return OPEN or DENY."""
        decision, _ = self.check_visitor(perception_data, repository)
        return decision
