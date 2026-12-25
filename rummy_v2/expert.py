"""Hand-written expert policy for Speed Rummy round 1.

The expert looks one card ahead. It scores a hand with a small formula
(`_Brain.value`), and every decision is "which option leaves the best hand":

  - draw:    take the discard if it beats the average card from the deck
  - buy:     only if the card plus a random penalty card improves the hand enough
  - go down: pick the sets that leave the least behind, after lay-offs
  - discard: throw the card whose loss hurts the hand least

It counts cards: a pair is only as good as the copies still unseen. It uses
only public information plus its own hand, enforced by `View`.

The numbers in `Weights` were tuned with `python -m rummy_v2.tune`. STRATEGY.md
explains the rules in plain English, how much each is worth, and which ideas
were tried and dropped.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from rummy_v2.actions import (
    Action,
    Buy,
    Discard,
    DrawDeck,
    DrawDiscard,
    GoDown,
    LayOff,
    PassBuy,
)
from rummy_v2.cards import Card, build_deck
from rummy_v2.env import card_to_rank_idx
from rummy_v2.state import (
    MAX_BUYS_PER_ROUND,
    MAX_WILDS_PER_MELD,
    NUM_PLAYERS,
    SET_SIZE,
    DownPile,
    GameState,
    Phase,
)

# Cards are handled as rank buckets: 0 = wild, 1..13 = ranks 2..A.
_BUCKETS = 14
_COPIES = [0] * _BUCKETS
_POINTS = [0] * _BUCKETS
for _card in build_deck():
    _COPIES[card_to_rank_idx(_card)] += 1
    _POINTS[card_to_rank_idx(_card)] = _card.point_value


@dataclass(frozen=True, slots=True)
class Weights:
    """Tunable numbers. Values are in "hand value" units: a card that belongs
    to one of the two sets being built is worth 1."""

    pair: float = 1.515  # two of the three cards for a set (a full set is 3)
    pair_outs: float = 0.045  # per unseen copy that would turn a pair into a set
    open_card: float = 0.245  # a card that can be laid off once we are down
    points: float = 0.012  # cost per point held while nobody is down
    points_per_down: float = 0.004  # extra cost per point for each player down
    points_when_low: float = 0.024  # extra when an opponent has <= 3 cards
    buy_margin: float = 0.271  # a buy must improve the hand by this
    buy_margin_per_down: float = -0.092  # moves that bar for each player down


@dataclass(frozen=True, slots=True)
class View:
    """Everything one player may legitimately know when it is their move."""

    phase: Phase
    seat: int
    hand: tuple[Card, ...]
    is_down: bool
    buys_used: int
    discard_pile: tuple[Card, ...]
    down_piles: tuple[tuple[DownPile, ...], ...]  # by seat
    hand_sizes: tuple[int, ...]  # by seat


def view(state: GameState) -> View:
    """What the player to act can see."""
    seat = to_act(state)
    me = state.players[seat]
    return View(
        phase=state.phase,
        seat=seat,
        hand=me.hand,
        is_down=me.is_down,
        buys_used=me.buys_used,
        discard_pile=state.discard_pile,
        down_piles=tuple(p.down_piles for p in state.players),
        hand_sizes=tuple(len(p.hand) for p in state.players),
    )


def to_act(state: GameState) -> int:
    if state.phase is Phase.BUY_CASCADE:
        return state.buy_offer_to
    return state.active_player


def expert_action(seen: View, weights: Weights = Weights()) -> Action:
    return _Brain(seen, weights).act()


class _Brain:
    """One decision. Rebuilt every time, so it holds no state between moves."""

    def __init__(self, view: View, weights: Weights) -> None:
        self.v = view
        self.w = weights
        self.hand = _count(view.hand)
        self.open = [False] * _BUCKETS
        self.wild_slots = 0
        unseen = list(_COPIES)
        for b, n in enumerate(self.hand):
            unseen[b] -= n
        for card in view.discard_pile:
            unseen[card_to_rank_idx(card)] -= 1
        for piles in view.down_piles:
            for pile in piles:
                self.open[pile.rank.value - 1] = True
                self.wild_slots += MAX_WILDS_PER_MELD - pile.num_wilds
                for card in pile.cards:
                    unseen[card_to_rank_idx(card)] -= 1
        self.unseen = unseen

        others = [s for s in range(NUM_PLAYERS) if s != view.seat]
        self.num_down = sum(1 for s in others if view.down_piles[s])
        self.point_cost = weights.points + weights.points_per_down * self.num_down
        if min(view.hand_sizes[s] for s in others) <= 3:
            self.point_cost += weights.points_when_low

    # -- decisions -------------------------------------------------------------

    def act(self) -> Action:
        if self.v.phase is Phase.AWAITING_DRAW:
            return DrawDiscard() if self._wants_discard() else DrawDeck()
        if self.v.phase is Phase.BUY_CASCADE:
            return Buy() if self._wants_buy() else PassBuy()
        if self.v.is_down:
            lay = self._lay_off()
            if lay is not None:
                return lay
        else:
            down = self._go_down()
            if down is not None:
                return down
        return self._discard()

    def _wants_discard(self) -> bool:
        if not self.v.discard_pile:
            return False
        top = card_to_rank_idx(self.v.discard_pile[-1])
        if self.v.is_down:
            return self._can_lay_off(top)
        return self._after_drawing(top) >= self._deck_average(
            self._after_drawing
        )

    def _wants_buy(self) -> bool:
        # Once down, a buy only adds cards we would have to get rid of again.
        if (
            self.v.is_down
            or not self.v.discard_pile
            or self.v.buys_used >= MAX_BUYS_PER_ROUND
        ):
            return False
        hand = list(self.hand)
        hand[card_to_rank_idx(self.v.discard_pile[-1])] += 1

        def with_penalty(b: int) -> float:
            hand[b] += 1
            value = self.value(hand)
            hand[b] -= 1
            return value

        gain = self._deck_average(with_penalty) - self.value(self.hand)
        return gain > self.w.buy_margin + self.w.buy_margin_per_down * self.num_down

    def _lay_off(self) -> LayOff | None:
        """Naturals first, then wilds. Always keep one card to discard."""
        if len(self.v.hand) < 2:
            return None
        for card in sorted(self.v.hand, key=lambda c: c.is_wild):
            for i in range(NUM_PLAYERS):
                seat = (self.v.seat + i) % NUM_PLAYERS
                for k, pile in enumerate(self.v.down_piles[seat]):
                    if (
                        pile.num_wilds < MAX_WILDS_PER_MELD
                        if card.is_wild
                        else pile.rank is card.rank
                    ):
                        return LayOff(card=card, target_player=seat, pile_index=k)
        return None

    def _go_down(self) -> GoDown | None:
        """Of all ways to go down, leave the fewest points behind, then the
        fewest cards."""
        best: tuple[tuple[int, int], tuple[int, int, int, int]] | None = None
        for r1, w1, rest1 in _sets(self.hand):
            for r2, w2, rest in _sets(rest1):
                if r2 < r1:
                    continue
                slots = self.wild_slots + 2 * MAX_WILDS_PER_MELD - w1 - w2
                left = [
                    0 if b and (self.open[b] or b in (r1, r2)) else n
                    for b, n in enumerate(rest)
                ]
                left[0] = max(0, left[0] - slots)
                points = sum(n * p for n, p in zip(left, _POINTS))
                cost = (points, sum(left))
                if best is None or cost < best[0]:
                    best = (cost, (r1, w1, r2, w2))
        if best is None:
            return None
        r1, w1, r2, w2 = best[1]
        pool = list(self.v.hand)
        return GoDown(set1=_pull_set(pool, r1, w1), set2=_pull_set(pool, r2, w2))

    def _discard(self) -> Discard:
        bucket = self._best_discard(self.hand)[1]
        return Discard(
            next(c for c in self.v.hand if card_to_rank_idx(c) == bucket)
        )

    # -- scoring ---------------------------------------------------------------

    def value(self, hand: list[int]) -> float:
        """How good a hand is. Higher is better."""
        cost = self.point_cost * sum(n * p for n, p in zip(hand, _POINTS))
        if self.v.is_down:
            return -cost
        w = self.w
        naturals = sorted(
            (b for b in range(1, _BUCKETS) if hand[b]),
            key=lambda b: (min(hand[b], SET_SIZE), self.unseen[b]),
            reverse=True,
        )
        wilds = hand[0]
        total = 0.0
        for b in naturals[:2]:
            size = min(hand[b], SET_SIZE)
            filled = min(SET_SIZE - size, MAX_WILDS_PER_MELD, wilds)
            wilds -= filled
            size += filled
            if size == SET_SIZE:
                total += SET_SIZE
            elif size == 2:
                total += w.pair + w.pair_outs * self.unseen[b]
            # A fourth copy lays off on our own set once we are down.
            total += w.open_card * max(0, hand[b] - SET_SIZE)
        for b in naturals[2:]:
            if self.open[b]:
                total += w.open_card * hand[b]
            elif hand[b] >= 2:
                total += w.pair_outs * self.unseen[b]
        return total - cost

    def _best_discard(self, hand: list[int]) -> tuple[float, int]:
        best = (float("-inf"), 0)
        for b in range(_BUCKETS):
            if not hand[b]:
                continue
            hand[b] -= 1
            value = self.value(hand)
            hand[b] += 1
            best = max(best, (value, b))
        return best

    def _after_drawing(self, bucket: int) -> float:
        hand = list(self.hand)
        hand[bucket] += 1
        return self._best_discard(hand)[0]

    def _deck_average(self, score: Callable[[int], float]) -> float:
        """Average of `score(bucket)` over the cards we cannot see."""
        total = sum(self.unseen)
        if total <= 0:
            return score(0)
        return sum(n * score(b) for b, n in enumerate(self.unseen) if n > 0) / total

    def _can_lay_off(self, bucket: int) -> bool:
        return self.open[bucket] if bucket else self.wild_slots > 0


def _count(cards: tuple[Card, ...]) -> list[int]:
    out = [0] * _BUCKETS
    for card in cards:
        out[card_to_rank_idx(card)] += 1
    return out


def _sets(hand: list[int]) -> list[tuple[int, int, list[int]]]:
    """Every (rank bucket, wilds used, cards left over) that forms one set."""
    out = []
    for b in range(1, _BUCKETS):
        for wilds in range(MAX_WILDS_PER_MELD + 1):
            if hand[b] >= SET_SIZE - wilds and hand[0] >= wilds:
                rest = list(hand)
                rest[b] -= SET_SIZE - wilds
                rest[0] -= wilds
                out.append((b, wilds, rest))
    return out


def _pull_set(pool: list[Card], bucket: int, wilds: int) -> tuple[Card, Card, Card]:
    """Remove one set's cards from `pool` and return them."""
    want = Counter({bucket: SET_SIZE - wilds, 0: wilds})
    taken = []
    for card in list(pool):
        b = card_to_rank_idx(card)
        if want[b] > 0:
            want[b] -= 1
            pool.remove(card)
            taken.append(card)
    a, b_, c = taken
    return (a, b_, c)
