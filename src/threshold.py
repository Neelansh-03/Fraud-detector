"""Choose the block and review cut-offs that cost the least, within the limits.

score >= block            -> block  (a wrongly blocked normal row costs false_block)
review <= score < block   -> review (costs review per row; the fraud is always caught)
score < review            -> allow  (a missed fraud costs its amount)
"""

from typing import Any

import numpy as np


def total_cost(
    y: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    block: float,
    review: float,
    costs: dict[str, Any],
) -> float:
    """Cost of one pair of cut-offs, following the rules at the top of this file."""
    blocked = scores >= block
    reviewed = (scores >= review) & ~blocked
    allowed = ~blocked & ~reviewed
    return float(
        costs["false_block"] * (blocked & (y == 0)).sum()
        + costs["review"] * reviewed.sum()
        + amounts[allowed & (y == 1)].sum()
    )


def candidates(scores: np.ndarray, grid: int) -> np.ndarray:
    """Cut-offs to try, high to low. Dense at the top, where the limits bite.

    The first is infinity, meaning "block (or review) nobody".
    """
    ordered = np.sort(scores)[::-1]
    ranks = np.unique(np.geomspace(1, len(ordered), grid).astype(int)) - 1
    return np.concatenate([[np.inf], np.unique(ordered[ranks])[::-1]])


def pick(
    y: np.ndarray, scores: np.ndarray, amounts: np.ndarray, costs: dict[str, Any]
) -> dict[str, float]:
    """Return {"block": t1, "review": t2} with the lowest total cost.

    Only pairs that meet all three rules may be chosen:
      t1 >= t2
      share of rows blocked  <= costs["max_block_share"]
      share of rows reviewed <= costs["max_review_share"]
    Try every pair from candidates(scores, costs["grid"]). If costs tie, any pair will do.
    """
    cutoffs = candidates(scores, costs["grid"])
    order = np.argsort(-scores, kind="stable")
    ranked, normal = scores[order], y[order] == 0
    rows = len(scores)
    # n_at[i]: how many rows score at least cutoffs[i]
    n_at = np.searchsorted(-ranked, -cutoffs, side="right")
    normals_above = np.concatenate([[0], np.cumsum(normal)])[n_at]
    fraud_amount_above = np.concatenate([[0.0], np.cumsum(amounts[order] * ~normal)])[n_at]
    missed = (amounts * (y == 1)).sum() - fraud_amount_above

    block, review = n_at[:, None], n_at[None, :]
    reviewed = review - block
    cost = (
        costs["false_block"] * normals_above[:, None]
        + costs["review"] * reviewed
        + missed[None, :]
    )
    allowed_pair = (
        (reviewed >= 0)
        & (block / rows <= costs["max_block_share"])
        & (reviewed / rows <= costs["max_review_share"])
    )
    best = np.unravel_index(np.argmin(np.where(allowed_pair, cost, np.inf)), cost.shape)
    return {"block": float(cutoffs[best[0]]), "review": float(cutoffs[best[1]])}
