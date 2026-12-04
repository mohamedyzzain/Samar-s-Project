"""Core gate controller orchestrating perception, strategy evaluation, and logging."""

from __future__ import annotations

import logging
import time
from typing import Any, Literal, Mapping, Protocol

import numpy as np

from src.core.access_strategy import (
    AccessDecision,
    AccessStrategy,
    EmergencyPriorityStrategy,
    ResidentVerificationStrategy,
    VisitorPassStrategy,
)
from src.database.repository import GateRepository
from src.perception.pipeline import PerceptionPipeline, PerceptionResult

logger = logging.getLogger(__name__)


class PerceptionProcessor(Protocol):
    """Structural interface for real or simulated perception pipelines."""

    def process_frame(self, frame: np.ndarray) -> PerceptionResult:
        """Process an image frame and return a unified perception payload."""
        ...


class GateController:
    """Orchestrates PerceptionPipeline, AccessStrategy selection, and gate audit logging."""

    def __init__(
        self,
        repository: GateRepository | None = None,
        pipeline: PerceptionProcessor | None = None,
        emergency_strategy: AccessStrategy | None = None,
        resident_strategy: AccessStrategy | None = None,
        visitor_strategy: AccessStrategy | None = None,
        max_fuzzy_distance: int = 0,
    ) -> None:
        """Initialize repository, optional perception pipeline, and decision strategies."""
        self._owns_repository = repository is None
        self.repository = repository if repository is not None else GateRepository()
        self._pipeline: PerceptionProcessor | None = pipeline
        self.max_fuzzy_distance = max(0, int(max_fuzzy_distance))
        self.emergency_strategy: AccessStrategy = (
            emergency_strategy
            if emergency_strategy is not None
            else EmergencyPriorityStrategy()
        )
        self.resident_strategy: AccessStrategy = (
            resident_strategy
            if resident_strategy is not None
            else ResidentVerificationStrategy(max_fuzzy_distance=self.max_fuzzy_distance)
        )
        self.visitor_strategy: AccessStrategy = (
            visitor_strategy
            if visitor_strategy is not None
            else VisitorPassStrategy()
        )

    @property
    def pipeline(self) -> PerceptionProcessor:
        """Lazily initialize the perception pipeline on first frame processing call."""
        if self._pipeline is None:
            self._pipeline = PerceptionPipeline()
        return self._pipeline

    def select_strategy(self, perception_data: Mapping[str, Any]) -> AccessStrategy:
        """Choose the emergency bypass strategy or standard resident verification strategy."""
        if bool(perception_data.get("is_emergency", False)):
            return self.emergency_strategy
        return self.resident_strategy

    def evaluate_perception(
        self,
        perception_data: Mapping[str, Any],
    ) -> AccessDecision:
        """Select strategies, evaluate access, execute gate action, and persist one audit log."""
        t0 = time.perf_counter()
        confidence = float(perception_data.get("confidence", 0.0))

        # 1. Zero-Latency Emergency Bypass
        if bool(perception_data.get("is_emergency", False)):
            strategy = self.emergency_strategy
            decision = strategy.evaluate(perception_data, self.repository)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            self._execute_gate_action(decision)
            if decision["action"] == "OPEN":
                self.repository.log_access(
                    decision["plate"] or "EMERGENCY",
                    decision["reason"],
                    action=decision["action"],
                    strategy=type(strategy).__name__,
                    confidence=confidence,
                    latency_ms=latency_ms,
                )
            self._emit_audit_log(decision, strategy, confidence, latency_ms)
            return decision

        # 2. Resident Verification (supports both enhanced check_resident and custom strategies)
        if isinstance(self.resident_strategy, ResidentVerificationStrategy):
            decision, resident_info = self.resident_strategy.check_resident(
                perception_data,
                self.repository,
            )
            used_strategy: AccessStrategy = self.resident_strategy
            notes = ""
            if resident_info is not None:
                notes = (
                    f"Resident: {resident_info['name']} "
                    f"(Apt {resident_info['apartment_num']}, "
                    f"match={resident_info['match_type']})"
                )
            elif decision["plate"] is not None:
                # 3. Temporary Visitor Pass fallback before denying
                if isinstance(self.visitor_strategy, VisitorPassStrategy):
                    vis_decision, visitor_info = self.visitor_strategy.check_visitor(
                        perception_data,
                        self.repository,
                    )
                else:
                    vis_decision = self.visitor_strategy.evaluate(
                        perception_data,
                        self.repository,
                    )
                    visitor_info = None

                if vis_decision["action"] == "OPEN":
                    decision = vis_decision
                    used_strategy = self.visitor_strategy
                    if visitor_info is not None:
                        notes = (
                            f"Visitor: {visitor_info['visitor_name']} "
                            f"(Host Apt {visitor_info['host_apartment']})"
                        )

            latency_ms = (time.perf_counter() - t0) * 1000.0
            self._execute_gate_action(decision)
            if decision["plate"] is not None:
                self.repository.log_access(
                    decision["plate"],
                    decision["reason"],
                    action=decision["action"],
                    strategy=type(used_strategy).__name__,
                    confidence=confidence,
                    latency_ms=latency_ms,
                    notes=notes,
                )
            self._emit_audit_log(decision, used_strategy, confidence, latency_ms)
            return decision

        # Fallback for injected custom resident_strategy implementations
        strategy = self.resident_strategy
        decision = strategy.evaluate(perception_data, self.repository)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._execute_gate_action(decision)
        self._emit_audit_log(decision, strategy, confidence, latency_ms)
        return decision

    def process_frame(self, frame: np.ndarray) -> AccessDecision:
        """Run the perception pipeline on a frame and evaluate gate access."""
        perception_data = self.pipeline.process_frame(frame)
        return self.evaluate_perception(perception_data)

    def manual_override(
        self,
        action: Literal["OPEN", "DENY"],
        operator: str = "Admin",
        reason: str = "Manual Gate Override",
        plate: str | None = None,
    ) -> AccessDecision:
        """Force a manual OPEN or DENY gate command and record an audit trail."""
        t0 = time.perf_counter()
        normalized_action: Literal["OPEN", "DENY"] = (
            "OPEN" if str(action).upper() == "OPEN" else "DENY"
        )
        status = f"Manual Override ({normalized_action})"
        resolved_plate = plate if plate else "MANUAL"
        decision: AccessDecision = {
            "action": normalized_action,
            "reason": status,
            "plate": resolved_plate,
        }
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._execute_gate_action(decision)
        self.repository.log_access(
            resolved_plate,
            status,
            action=normalized_action,
            strategy="ManualOverride",
            confidence=1.0,
            latency_ms=latency_ms,
            notes=f"Operator: {operator} | {reason}",
        )
        logger.info(
            "Manual gate override: operator=%s action=%s reason=%r",
            operator,
            normalized_action,
            reason,
        )
        return decision

    def _execute_gate_action(self, decision: AccessDecision) -> None:
        """Execute (simulate) hardware gate actuator command based on decision."""
        logger.info(
            "Gate command executed: action=%s reason=%r plate=%r",
            decision["action"],
            decision["reason"],
            decision["plate"],
        )

    def _emit_audit_log(
        self,
        decision: AccessDecision,
        strategy: AccessStrategy,
        confidence: float,
        latency_ms: float,
    ) -> None:
        """Emit structured runtime audit log."""
        logger.info(
            "Access event logged: strategy=%s action=%s reason=%r plate=%r confidence=%.3f latency_ms=%.2f",
            type(strategy).__name__,
            decision["action"],
            decision["reason"],
            decision["plate"],
            confidence,
            latency_ms,
        )

    def close(self) -> None:
        """Close the repository connection if owned by this controller."""
        if self._owns_repository and self.repository is not None:
            self.repository.close()

    def __enter__(self) -> GateController:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
