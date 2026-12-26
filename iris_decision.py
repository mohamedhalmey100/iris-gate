"""iris_decision.py – Frame-level verification decision policy for IRISGATE.

Evaluates per-frame cosine similarities against enrolled templates and decides
whether to grant or deny access based on threshold, inter-identity margin,
valid frame count, and frame-level hit consistency.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class Policy:
    threshold: float = 0.468
    margin: float = 0.05
    min_valid_frames: int = 3
    min_frame_hits: int = 2
    threshold_source: str = "checkpoint"
    margin_source: str = "default"

    def describe(self) -> str:
        return (
            f"thr={self.threshold:.3f} ({self.threshold_source}), "
            f"margin={self.margin:.3f} ({self.margin_source}), "
            f"min_valid={self.min_valid_frames}, min_hits={self.min_frame_hits}"
        )


@dataclass
class Decision:
    granted: bool
    reason: str
    best_id: str
    best_score: float
    second_id: Optional[str]
    second_score: Optional[float]
    margin: float
    hits: int
    n_valid: int


def frame_score_matrix(embs, templates):
    """Compute (N_frames, N_employees) matrix of max cosine similarities."""
    E = np.stack(embs)  # (N_frames, D)
    cols = []
    for tpl in templates:
        # tpl shape: (K_stored, D)
        sim = E @ tpl.T  # (N_frames, K_stored)
        cols.append(sim.max(axis=1))
    return np.stack(cols, axis=1)  # (N_frames, N_employees)


def decide(F, ids, policy: Policy, n_attempt_frames: Optional[int] = None) -> Decision:
    """Apply threshold, margin, and per-frame hit checks on score matrix *F*."""
    n_valid, n_emps = F.shape
    req_valid = min(policy.min_valid_frames, max(1, n_attempt_frames or n_valid))
    req_hits = min(policy.min_frame_hits, n_valid)

    mean_scores = F.mean(axis=0)
    order = np.argsort(-mean_scores)
    best_idx = int(order[0])
    best_id = ids[best_idx]
    best_score = float(mean_scores[best_idx])

    if n_emps >= 2:
        second_idx = int(order[1])
        second_id = ids[second_idx]
        second_score = float(mean_scores[second_idx])
        margin = best_score - second_score
    else:
        second_id = None
        second_score = None
        margin = float("inf")

    winners = F.argmax(axis=1)
    hits = int(((F[:, best_idx] >= policy.threshold) & (winners == best_idx)).sum())

    if n_valid < req_valid:
        return Decision(
            granted=False,
            reason=f"Not enough valid iris frames ({n_valid}/{req_valid})",
            best_id=best_id, best_score=best_score,
            second_id=second_id, second_score=second_score,
            margin=margin, hits=hits, n_valid=n_valid,
        )

    if best_score < policy.threshold:
        return Decision(
            granted=False,
            reason="Not recognised (below threshold)",
            best_id=best_id, best_score=best_score,
            second_id=second_id, second_score=second_score,
            margin=margin, hits=hits, n_valid=n_valid,
        )

    if n_emps >= 2 and margin < policy.margin:
        return Decision(
            granted=False,
            reason=f"Ambiguous match ({best_id} vs {second_id})",
            best_id=best_id, best_score=best_score,
            second_id=second_id, second_score=second_score,
            margin=margin, hits=hits, n_valid=n_valid,
        )

    if hits < req_hits:
        return Decision(
            granted=False,
            reason=f"Inconsistent frames ({hits}/{n_valid} hits)",
            best_id=best_id, best_score=best_score,
            second_id=second_id, second_score=second_score,
            margin=margin, hits=hits, n_valid=n_valid,
        )

    return Decision(
        granted=True,
        reason="Access granted",
        best_id=best_id, best_score=best_score,
        second_id=second_id, second_score=second_score,
        margin=margin, hits=hits, n_valid=n_valid,
    )
