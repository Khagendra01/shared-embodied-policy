"""Deterministic lift and checkpoint helpers for evaluator-side pilot runs."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any, Callable

from sep.runtime import CheckpointExecutor, Decision, Evidence


class CheckpointPilot:
    def __init__(self, mode: str, *, max_verifications: int = 3) -> None:
        if mode not in {"worker_only", "oracle"}:
            raise ValueError("pilot mode must be worker_only or oracle")
        self.mode = mode
        self.max_verifications = max_verifications
        self.initial_eef_z: float | None = None
        self.minimum_eef_z: float | None = None
        self.initial_bowl_z: float | None = None
        self.lift_dip_threshold_m = 0.10
        self.dipped = False
        self.revision = 1
        self.verifications = 0
        self.slip_injected = False
        self.accepted = False
        self.lift_finished = False
        self.events: list[dict[str, Any]] = []
        self.executor = CheckpointExecutor("libero-task-0")

    def observe_lift(self, eef_z: float) -> bool:
        """Trigger after the required descent and a 3.5cm rise from the running minimum."""
        eef_z = float(eef_z)
        if not math.isfinite(eef_z) or self.accepted or self.lift_finished or self.verifications >= self.max_verifications:
            return False
        if self.initial_eef_z is None:
            self.initial_eef_z = self.minimum_eef_z = eef_z
            return False
        assert self.minimum_eef_z is not None
        self.minimum_eef_z = min(self.minimum_eef_z, eef_z)
        if self.minimum_eef_z < self.initial_eef_z - self.lift_dip_threshold_m:
            self.dipped = True
        if self.dipped and eef_z >= self.minimum_eef_z + 0.035:
            self.dipped = False
            self.lift_finished = True
            self.events.append({"type": "lift_trigger", "eef_z": eef_z,
                                "minimum_eef_z": self.minimum_eef_z,
                                "required_dip_m": self.lift_dip_threshold_m,
                                "required_rise_m": 0.035,
                                "timestamp": datetime.now(timezone.utc).isoformat()})
            return True
        return False

    @staticmethod
    def _vector(value: Any) -> tuple[float, float, float] | None:
        try:
            result = tuple(float(v) for v in value)
        except (TypeError, ValueError):
            return None
        if len(result) != 3 or not all(math.isfinite(v) for v in result):
            return None
        return result  # type: ignore[return-value]

    def verify_fresh(self, evidence_factory: Callable[[], tuple[Any, Any]]) -> bool | None:
        """Request a blocking checkpoint, then obtain genuinely fresh evidence."""
        if self.mode != "oracle":
            self.events.append({"type": "worker_verification_skipped", "timestamp": datetime.now(timezone.utc).isoformat()})
            return None
        if self.verifications >= self.max_verifications:
            self.events.append({"type": "verification_limit", "limit": self.max_verifications})
            return None
        checkpoint_id = f"lift-check-{self.verifications + 1}"
        request_event = self.executor.request_checkpoint(checkpoint_id)
        bowl_value, eef_value = evidence_factory()
        observed_at = datetime.now(timezone.utc)
        bowl, eef = self._vector(bowl_value), self._vector(eef_value)
        held = bool(bowl is not None and eef is not None and self.initial_bowl_z is not None
                    and bowl[2] >= self.initial_bowl_z + 0.02
                    and math.dist(bowl, eef) < 0.12)
        evidence = Evidence(f"ground-truth-{self.verifications + 1}", observed_at,
                            "evaluator-only bowl/eef state obtained after checkpoint request")
        if held:
            result = self.executor.decide(Decision.ACCEPT, checkpoint_id=checkpoint_id,
                                          revision=self.executor.revision, evidence=[evidence],
                                          note="oracle held-condition accepted")
            self.accepted = result.outcome == "accepted"
        else:
            result = self.executor.decide(Decision.REVISE, checkpoint_id=checkpoint_id,
                                          revision=self.executor.revision,
                                          note="oracle intervention: held condition false; retain original task goal")
            self.revision += 1
            self.lift_dip_threshold_m = 0.02
            if eef is not None:
                self.initial_eef_z = self.minimum_eef_z = eef[2]
            self.dipped = False
            self.lift_finished = False
        self.verifications += 1
        self.events.append({"type": "checkpoint", "checkpoint_id": checkpoint_id,
                            "outcome": result.outcome, "decision": result.decision,
                            "held": held, "mode": "oracle", "intervention": not held,
                            "evidence_access": "evaluator_only", "requested_at": request_event.timestamp.isoformat(),
                            "timestamp": observed_at.isoformat(),
                            "verification_latency_s": (observed_at - request_event.timestamp).total_seconds()})
        return held

    def step_hook(self, env: Any, obs: Any, *, inject: bool, action_transform: Any,
                  fresh_observation: Callable[[], Any], max_physical_steps: int) -> tuple[Any, bool, list[Any], int, bool | None]:
        """Run the slip hook after lift; return obs, clear-queue, frames, steps, held."""
        if self.mode == "oracle" and self.verifications < self.max_verifications:
            checkpoint_id = f"lift-check-{self.verifications + 1}"
            request_event = self.executor.request_checkpoint(checkpoint_id)
        else:
            checkpoint_id = None
            request_event = None
        frames: list[Any] = []
        consumed = 0
        open_action = None
        if inject and not self.slip_injected and max_physical_steps > 0:
            raw_open = [0., 0., 0., 0., 0., 0., 1.]
            open_action = action_transform(raw_open, "openvla")
            if len(open_action) != 7 or open_action[-1] >= 0:
                raise ValueError("OFT gripper transform did not produce the expected negative=open action")
            for _ in range(min(10, max_physical_steps)):
                obs, _, _, _ = env.step(list(open_action))
                consumed += 1
                self.events.append({"type": "injected_action", "step_offset": consumed - 1,
                                    "timestamp": datetime.now(timezone.utc).isoformat(),
                                    "raw_action": raw_open, "executed_action": list(open_action),
                                    "evaluator_access": "evaluator_only"})
                try:
                    frames.append(obs["agentview_image"][::-1, ::-1].copy())
                except (KeyError, TypeError, AttributeError):
                    pass
            self.slip_injected = True
        held = None
        clear_queue = False
        # Match the sensor refresh in both comparator arms. Only the oracle may
        # use ground-truth state for its decision; the worker receives its usual
        # images/proprioception from the same newly sampled observation.
        fresh = fresh_observation()
        obs = fresh
        if checkpoint_id is not None:
            bowl, eef = fresh.get("akita_black_bowl_1_pos"), fresh.get("robot0_eef_pos")
            held_value = self._held(bowl, eef)
            evidence = Evidence(f"ground-truth-{self.verifications + 1}", datetime.now(timezone.utc),
                                "evaluator-only fresh observation after checkpoint request")
            if held_value:
                result = self.executor.decide(Decision.ACCEPT, checkpoint_id=checkpoint_id,
                                              revision=self.executor.revision, evidence=[evidence],
                                              note="oracle held-condition accepted")
                self.accepted = result.outcome == "accepted"
            else:
                result = self.executor.decide(Decision.REVISE, checkpoint_id=checkpoint_id,
                                              revision=self.executor.revision,
                                              note="oracle intervention: held condition false; retain original task goal")
                clear_queue = True
                self.revision += 1
                self.lift_dip_threshold_m = 0.02
                eef_vec = self._vector(eef)
                if eef_vec:
                    self.initial_eef_z = self.minimum_eef_z = eef_vec[2]
                self.dipped = False
                self.lift_finished = False
            held = held_value
            self.verifications += 1
            self.events.append({"type": "checkpoint", "checkpoint_id": checkpoint_id,
                                "outcome": result.outcome, "decision": result.decision,
                                "held": held_value, "mode": "oracle", "intervention": not held_value,
                                "evidence_access": "evaluator_only",
                                "requested_at": request_event.timestamp.isoformat() if request_event else None,
                                "timestamp": evidence.observed_at.isoformat(),
                                "verification_latency_s": (evidence.observed_at - request_event.timestamp).total_seconds() if request_event else None})
        if consumed:
            self.events.append({"type": "slip_injection", "actions": consumed,
                                "gripper_action": list(open_action), "mode": self.mode,
                                "timestamp": datetime.now(timezone.utc).isoformat()})
        return obs, clear_queue, frames, consumed, held

    def _held(self, bowl_value: Any, eef_value: Any) -> bool:
        bowl, eef = self._vector(bowl_value), self._vector(eef_value)
        return bool(bowl is not None and eef is not None and self.initial_bowl_z is not None
                    and bowl[2] >= self.initial_bowl_z + 0.02 and math.dist(bowl, eef) < 0.12)

    def set_initial_bowl(self, bowl_position: Any) -> None:
        bowl = self._vector(bowl_position)
        self.initial_bowl_z = bowl[2] if bowl else None


__all__ = ["CheckpointPilot"]
