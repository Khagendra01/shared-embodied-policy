"""A small, auditable checkpoint executor.

The executor records every transition as a JSONL-friendly event.  A blocking
checkpoint can be released only by ACCEPT for its current goal revision and
checkpoint id, backed by evidence newer than the checkpoint request.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
import json
from typing import Any, Iterable


class Decision(str, Enum):
    WAIT = "WAIT"
    ACCEPT = "ACCEPT"
    REVISE = "REVISE"
    VERIFY = "VERIFY"


class ExecutionState(str, Enum):
    READY = "READY"
    BLOCKED = "BLOCKED"
    RUNNING = "RUNNING"
    COMPLETE = "COMPLETE"


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    observed_at: datetime
    detail: str = ""

    def __post_init__(self) -> None:
        if self.observed_at.tzinfo is None:
            raise ValueError("evidence timestamps must be timezone-aware")


@dataclass(frozen=True)
class Event:
    timestamp: datetime
    state: str
    goal_id: str
    subgoal_revision: int
    checkpoint_id: str | None
    decision: str
    kind: str
    outcome: str
    evidence: tuple[dict[str, Any], ...] = ()
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["timestamp"] = self.timestamp.isoformat()
        return result


class CheckpointExecutor:
    """Single-goal state machine with one active blocking checkpoint."""

    def __init__(self, goal_id: str, *, clock=None) -> None:
        if not goal_id:
            raise ValueError("goal_id is required")
        self.goal_id = goal_id
        self.revision = 1
        self.state = ExecutionState.READY
        self.checkpoint_id: str | None = None
        self._requested_at: datetime | None = None
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self.events: list[Event] = []
        self._record(Decision.WAIT, note="executor initialized")

    def _now(self) -> datetime:
        value = self._clock()
        if value.tzinfo is None:
            raise ValueError("clock must return timezone-aware timestamps")
        return value

    def _record(self, decision: Decision, evidence: Iterable[Evidence] = (), note: str = "",
                *, kind: str = "decision", outcome: str = "recorded") -> Event:
        ev = tuple({"evidence_id": e.evidence_id, "observed_at": e.observed_at.isoformat(), "detail": e.detail} for e in evidence)
        event = Event(self._now(), self.state.value, self.goal_id, self.revision,
                      self.checkpoint_id, decision.value, kind, outcome, ev, note)
        self.events.append(event)
        return event

    @property
    def worker_may_run(self) -> bool:
        return self.state in (ExecutionState.READY, ExecutionState.RUNNING)

    def request_checkpoint(self, checkpoint_id: str, *, blocking: bool = True) -> Event:
        if self.state == ExecutionState.COMPLETE:
            raise RuntimeError("completed goal cannot request a checkpoint")
        if not checkpoint_id:
            raise ValueError("checkpoint_id is required")
        if self.state == ExecutionState.BLOCKED:
            raise RuntimeError("cannot replace an active blocking checkpoint")
        self.checkpoint_id = checkpoint_id
        self._requested_at = self._now()
        if blocking:
            self.state = ExecutionState.BLOCKED
        return self._record(Decision.VERIFY, note="checkpoint requested", kind="checkpoint_requested")

    def decide(self, decision: Decision | str, *, checkpoint_id: str,
               revision: int, evidence: Iterable[Evidence] = (), note: str = "",
               revised_goal_id: str | None = None) -> Event:
        decision = Decision(decision)
        if revised_goal_id is not None and (not isinstance(revised_goal_id, str) or
                                             not revised_goal_id.strip()):
            raise ValueError("revised_goal_id must be a non-empty string when provided")
        if revised_goal_id is not None and decision != Decision.REVISE:
            raise ValueError("revised_goal_id is only valid with REVISE")
        evidence = tuple(evidence)
        now = self._now()
        if any(e.observed_at > now for e in evidence):
            raise ValueError("evidence cannot be timestamped in the future")
        if self.state == ExecutionState.COMPLETE:
            return self._record(decision, evidence, "completed goal ignores decisions",
                                kind="decision_ignored", outcome="ignored")
        matches = revision == self.revision and checkpoint_id == self.checkpoint_id
        if decision == Decision.REVISE:
            if not matches:
                return self._record(decision, evidence, "stale decision ignored",
                                    kind="decision_ignored", outcome="ignored")
            if revised_goal_id is not None:
                self.goal_id = revised_goal_id
            self.revision += 1
            self.checkpoint_id = None
            self._requested_at = None
            self.state = ExecutionState.READY
            return self._record(decision, evidence, note or "goal revised; prior checkpoint invalidated",
                                kind="goal_revised", outcome="applied")
        if decision == Decision.WAIT:
            # In particular, a WAIT can never release an active blocking checkpoint.
            return self._record(decision, evidence, note or "waiting; worker remains gated if blocked",
                                kind="decision", outcome="recorded")
        if not matches:
            return self._record(decision, evidence, note or "stale decision ignored",
                                kind="decision_ignored", outcome="ignored")
        if decision == Decision.ACCEPT:
            fresh = [e for e in evidence if self._requested_at is not None and e.observed_at > self._requested_at]
            if not fresh:
                return self._record(Decision.VERIFY, evidence, "accept ignored; fresh post-checkpoint evidence required",
                                    kind="decision_ignored", outcome="ignored")
            self.state = ExecutionState.RUNNING
            return self._record(decision, fresh, note or "matching checkpoint accepted with fresh evidence",
                                kind="checkpoint_acceptance", outcome="accepted")
        # VERIFY records the request for evidence and intentionally leaves state intact.
        return self._record(decision, evidence, note or "verification requested; evidence required",
                            kind="verification", outcome="recorded")

    def check_timeout(self, timeout: timedelta) -> Event | None:
        if self.state != ExecutionState.BLOCKED or self._requested_at is None:
            return None
        if self._now() - self._requested_at < timeout:
            return None
        self._requested_at = self._now()
        return self._record(Decision.VERIFY, note="checkpoint timed out; still blocked and fresh evidence requested",
                            kind="checkpoint_timeout", outcome="evidence_requested")

    def revise_goal(self, *, goal_id: str | None = None, note: str = "") -> Event:
        """Explicitly start a new subgoal revision, including after completion."""
        if goal_id is not None:
            if not goal_id:
                raise ValueError("goal_id cannot be empty")
            self.goal_id = goal_id
        self.revision += 1
        self.checkpoint_id = None
        self._requested_at = None
        self.state = ExecutionState.READY
        return self._record(Decision.REVISE, note=note or "goal revised; prior checkpoint invalidated",
                            kind="goal_revised", outcome="applied")

    def complete(self, *, evidence: Iterable[Evidence] = (), note: str = "") -> Event:
        if not self.worker_may_run:
            raise RuntimeError("cannot complete while blocked")
        evidence = tuple(evidence)
        if any(e.observed_at > self._now() for e in evidence):
            raise ValueError("evidence cannot be timestamped in the future")
        self.state = ExecutionState.COMPLETE
        return self._record(Decision.ACCEPT, evidence, note or "goal completion recorded",
                            kind="goal_completion", outcome="completed")

    def to_jsonl(self) -> str:
        return "".join(json.dumps(event.as_dict(), sort_keys=True) + "\n" for event in self.events)


def demo_episode() -> list[dict[str, Any]]:
    """Return a deterministic episode showing stale accept, timeout, fresh accept."""
    now = [datetime(2025, 1, 1, tzinfo=timezone.utc)]
    executor = CheckpointExecutor("demo-goal", clock=lambda: now[0])
    executor.request_checkpoint("review-1")
    executor.decide(Decision.ACCEPT, checkpoint_id="review-1", revision=0,
                    evidence=[Evidence("stale", now[0], "old revision")])
    now[0] += timedelta(seconds=30)
    executor.check_timeout(timedelta(seconds=10))
    executor.decide(Decision.WAIT, checkpoint_id="review-1", revision=1)
    now[0] += timedelta(seconds=1)
    executor.decide(Decision.ACCEPT, checkpoint_id="review-1", revision=1,
                    evidence=[Evidence("fresh-1", now[0], "review complete")])
    return [event.as_dict() for event in executor.events]
