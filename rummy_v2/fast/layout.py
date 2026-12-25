"""Action and observation layout shared by the C++ simulator, the network and
the Python adapter. `sim.py` checks these numbers against the compiled library.

A card is a "bucket": 0 = wild, 1..13 = ranks 2..A (`env.card_to_rank_idx`).
"""

from __future__ import annotations

NUM_BUCKETS: int = 14

ACT_DECK: int = 0
ACT_TAKE: int = 1
ACT_BUY: int = 2
ACT_PASS: int = 3
ACT_DISCARD: int = 4  # + bucket
ACT_MELD: int = 18  # + (rank bucket - 1) * 3 + wilds used
NUM_MELDS: int = 39
NUM_ACTIONS: int = 57

RANK_FEATURES: int = 20
GLOBAL_FEATURES: int = 34
OBS_SIZE: int = NUM_BUCKETS * RANK_FEATURES + GLOBAL_FEATURES
EXTRA_PER_RANK: int = 5
EXTRA_SIZE: int = NUM_BUCKETS * EXTRA_PER_RANK

# Observations are small integers; the network divides by these.
RANK_SCALE: tuple[float, ...] = (3, 8, 1, 1, 4, 1, 4, 8, 1, 3, *([2.0] * 5), *([2.0] * 5))
GLOBAL_SCALE: tuple[float, ...] = (
    1, 1, 1, 1, 1, 3, 11, 20, 41, 40, 60,
    *([11.0] * 5), *([1.0] * 5), *([3.0] * 5), *([1.0] * 5),
    5, 11, 1,
)
