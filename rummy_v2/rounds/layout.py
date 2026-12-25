"""Numbers shared by the six-round simulator, network and Python adapter.
`sim.py` checks them against the compiled library.

Suits matter once there are runs, so a card is an id: 0 = wild, otherwise
1 + 13 * suit + (rank - 2), with suits in `Suit` order (S, H, D, C). The ids of
the black twos are never used, because those cards are wild.
"""

from __future__ import annotations

from rummy_v2.cards import Card, Rank, Suit

SUITS: tuple[Suit, ...] = tuple(Suit)
NUM_CARDS: int = 53

ACT_DECK: int = 0
ACT_TAKE: int = 1
ACT_BUY: int = 2
ACT_PASS: int = 3
ACT_DISCARD: int = 4  # + card id
ACT_SET: int = 57  # + (rank - 2) * 3 + wilds used
NUM_SETS: int = 39
ACT_RUN: int = 96  # + suit * 11 + (low - 1); wilds fill whatever is missing
NUM_RUNS: int = 44
NUM_ACTIONS: int = 140

# Per card: own, unseen, top of discard, second, can be laid off, then for each
# opponent in turn order: known to hold it, has thrown it away.
CARD_FEATURES: int = 15
CARD_PART: int = NUM_CARDS * CARD_FEATURES
RANK_PART: int = 13  # 1 if a set of this rank is on the table
GLOBAL_FEATURES: int = 50
OBS_SIZE: int = CARD_PART + RANK_PART + GLOBAL_FEATURES
EXTRA_PER_CARD: int = 5  # opponents' true hands, for the training critic only
EXTRA_SIZE: int = NUM_CARDS * EXTRA_PER_CARD

CARD_SCALE: tuple[float, ...] = (1, 2, 1, 1, 1, *([1.0] * 10))
GLOBAL_SCALE: tuple[float, ...] = (
    1, 1, 1, 1,  # phase: draw, buy, play, laying down
    *([1.0] * 6),  # round
    2, 3,  # sets and runs still to lay
    1, 3, 11, 20,  # down, buys left, hand size, points / 5
    41, 40, 60,  # draw pile, discard pile, turns
    *([11.0] * 5), *([1.0] * 5), *([3.0] * 5), *([1.0] * 5),  # opponents: size, down, buys left, on turn
    *([10.0] * 5),  # opponents' totals minus own, / 5
    3, 11, 1, 5, 4, 1,  # players down, smallest hand, on turn, players ahead, wild slots, must discard
)
assert len(GLOBAL_SCALE) == GLOBAL_FEATURES


def card_id(card: Card) -> int:
    if card.is_wild:
        return 0
    assert card.suit is not None
    return 1 + 13 * SUITS.index(card.suit) + card.rank.value - 2


def natural(suit: int, rank: int) -> int:
    """Card id of a suit index and rank value (2..14)."""
    return 1 + 13 * suit + rank - 2


def example_card(cid: int) -> Card:
    """A card with this id (a joker for wilds)."""
    if cid == 0:
        return Card(Rank.JOKER, None)
    return Card(Rank((cid - 1) % 13 + 2), SUITS[(cid - 1) // 13])
