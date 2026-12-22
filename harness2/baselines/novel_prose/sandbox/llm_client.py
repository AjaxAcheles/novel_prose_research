"""Per-scene interface to a native Proposer, with a hard call budget."""
from __future__ import annotations

from dataclasses import dataclass, field
from time import monotonic, thread_time

MAX_LLM_CALLS = 3


class CallBudgetExceeded(RuntimeError):
    """A pipeline attempted to exceed its allotted model calls."""


@dataclass
class LLMClient:
    proposer: object
    scene_id: str
    max_calls: int = MAX_LLM_CALLS
    _log: list[dict] = field(default_factory=list, init=False, repr=False)
    _provider_cpu_seconds: float = field(default=0.0, init=False, repr=False)
    budget_exceeded: bool = field(default=False, init=False)

    def __post_init__(self):
        if type(self.max_calls) is not int or not 0 <= self.max_calls <= MAX_LLM_CALLS:
            raise ValueError(f"max_calls must be between 0 and {MAX_LLM_CALLS}")

    @property
    def calls(self) -> int:
        return len(self._log)

    @property
    def provider_cpu_seconds(self) -> float:
        return self._provider_cpu_seconds

    @property
    def log(self) -> list[dict]:
        return [row.copy() for row in self._log]

    def complete(self, prompt: str, *, system: str = "") -> str:
        if self.calls >= self.max_calls:
            self.budget_exceeded = True
            raise CallBudgetExceeded(f"{self.scene_id} exceeds its {self.max_calls}-call budget")
        label = f"{self.scene_id}-rewrite-{self.calls + 1}"
        entry = {"label": label, "status": "failed"}
        self._log.append(entry)
        start, cpu_start = monotonic(), thread_time()
        try:
            reply = self.proposer.call(prompt, None, label, system=system, max_attempts=1)
            entry.update(status="ok", channel=reply.channel, cached=reply.cached)
            return reply.text
        finally:
            self._provider_cpu_seconds += thread_time() - cpu_start
            entry["wall_seconds"] = round(monotonic() - start, 3)
