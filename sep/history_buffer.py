"""Bounded actor-only observation and executed-action history."""
from __future__ import annotations

from collections import deque
import math
from typing import Any, Iterable


class ActorHistoryBuffer:
    """Keep an eight-step actor sensor/action window without copying images.

    Observations accept only step, images, and proprioception. The caller owns
    image copying before recording. Actions are the commands actually executed
    at their observation step and become visible only to later observations.
    """

    VERSION = "actor_window8_v1"

    def __init__(self, window: int = 8) -> None:
        if type(window) is not int or window != 8:
            raise ValueError("ActorHistoryBuffer supports window=8 only")
        self.window = window
        self._observations: deque[dict[str, Any]] = deque(maxlen=window + 1)
        # Preserve the full past window even if the current command was just
        # recorded; snapshot still excludes that current command.
        self._actions: deque[tuple[int, tuple[float, ...]]] = deque(maxlen=window + 1)
        self._current_step: int | None = None

    @staticmethod
    def _validate_step(step: int) -> None:
        if type(step) is not int or step < 0:
            raise ValueError("step must be a non-negative integer")

    @staticmethod
    def _finite_vector(values: Iterable[Any], size: int, label: str) -> tuple[float, ...]:
        try:
            result = tuple(float(value) for value in values)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{label} must be a finite vector of length {size}") from exc
        if len(result) != size or not all(math.isfinite(value) for value in result):
            raise ValueError(f"{label} must be a finite vector of length {size}")
        return result

    def record(self, step: int, primary: Any, wrist: Any, proprio: Iterable[Any]) -> None:
        """Record or refresh the current observation; never copy image objects."""
        self._validate_step(step)
        prop = self._finite_vector(proprio, 8, "proprio")
        if self._current_step is None:
            if step != 0:
                raise ValueError("first observation must be step 0")
        elif step == self._current_step:
            pass  # Fresh camera capture at the same physical state.
        elif step == self._current_step + 1:
            pass
        else:
            raise ValueError("observation steps must be current or consecutive forward steps")

        item = {"step": step, "primary": primary, "wrist": wrist, "proprio": prop}
        if step == self._current_step:
            self._observations[-1] = item
        else:
            self._observations.append(item)
            self._current_step = step

    def record_action(self, step: int, action: Iterable[Any]) -> None:
        """Record the executed seven-dimensional command for the current step."""
        self._validate_step(step)
        if self._current_step is None or step != self._current_step:
            raise ValueError("action step must match the current observation step")
        if self._actions and self._actions[-1][0] == step:
            raise ValueError("an action is already recorded for this step")
        values = self._finite_vector(action, 7, "action")
        if any(value < -1.0 or value > 1.0 for value in values):
            raise ValueError("action values must lie in [-1, 1]")
        self._actions.append((step, values))

    def snapshot(self, step: int) -> dict[str, Any]:
        """Return a causal actor window ending before the current command."""
        self._validate_step(step)
        if self._current_step is None or step != self._current_step:
            raise ValueError("snapshot step must match the current observation step")
        earliest = self._observations[0]["step"]
        requested_past_step = max(0, step - self.window)
        past_step = max(earliest, requested_past_step)
        past = next((row for row in self._observations if row["step"] == past_step), None)
        if past is None:
            # This occurs only before a full window has accumulated; the oldest
            # retained observation is the earliest available causal frame.
            past = self._observations[0]
        prior_actions = [(action_step, action) for action_step, action in self._actions
                         if action_step < step][-self.window:]
        return {
            "version": self.VERSION,
            "physical_steps_ago": step - past["step"],
            "proprio": past["proprio"],
            "recent_controller_actions": [action for _, action in prior_actions],
            "_raw_images": (past["primary"], past["wrist"]),
        }
