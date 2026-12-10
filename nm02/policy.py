"""Conservative, transparent precision selection. Decisions apply per independent inference request.

No quality guarantee is inferred from activation-only errors. All candidates must pass
held-out full-model PPL and memory gates before they may be selected.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class Candidate:
    name: str
    ppl: float
    prefill_tps: float
    decode_tps: float
    peak_rss_mib: float
    artifact_mib: float

    def __post_init__(self):
        if not all(math.isfinite(v) and v > 0 for v in (
            self.ppl, self.prefill_tps, self.decode_tps, self.peak_rss_mib, self.artifact_mib
        )):
            raise ValueError("Candidate metrics must be finite and positive")


def select(
    candidates: Mapping[str, Candidate], *,
    reference: str = "BF16", max_relative_ppl: float = 0.05,
    memory_budget_mib: float = math.inf, prompt_tokens: int = 128,
    generated_tokens: int = 64, transition_seconds: float = 0.0,
    resident: str | None = None,
) -> dict:
    if reference not in candidates:
        raise ValueError(f"Missing full-precision quality reference {reference}")
    if max_relative_ppl < 0 or memory_budget_mib <= 0 or min(prompt_tokens, generated_tokens) < 0:
        raise ValueError("Invalid quality/memory/token budget")
    if transition_seconds < 0 or not math.isfinite(transition_seconds):
        raise ValueError("Transition cost must be finite and nonnegative")
    reference_ppl = candidates[reference].ppl
    legal = {}
    rejected = {}
    for name, c in candidates.items():
        reasons = []
        if c.ppl > reference_ppl * (1 + max_relative_ppl):
            reasons.append("quality")
        if c.peak_rss_mib > memory_budget_mib:
            reasons.append("memory")
        if reasons:
            rejected[name] = reasons
            continue
        estimate = prompt_tokens / c.prefill_tps + generated_tokens / c.decode_tps
        # Switching between GGUFs here RELOADS the entire model. Never label it hot per-token.
        if resident is not None and name != resident:
            estimate += transition_seconds
        legal[name] = estimate
    if not legal:
        return {"selected": None, "reason": "no candidate passed hard constraints",
                "estimates_s": {}, "rejected": rejected}
    chosen = min(legal, key=lambda n: (legal[n], candidates[n].peak_rss_mib, n))
    return {"selected": chosen, "reason": "minimum estimated end-to-end request time among legal variants",
            "estimates_s": legal, "rejected": rejected}
