"""A simple rule-based player for every round.

It always works toward the go-down plan that is closest to complete: the
combination of sets and runs its hand covers best. It keeps cards in the plan,
takes or buys cards that advance it, and throws the most expensive card that
does not. It is a yardstick for all six rounds, not a tuned expert; for round 1
`expert.py` is stronger.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache

from rummy_v2.actions import (
    Action,
    Buy,
    Discard,
    DrawDeck,
    DrawDiscard,
    GoDown,
    LayOff,
    PassBuy,
    go_down_options,
    pile_accepts,
)
from rummy_v2.cards import Card, Rank, Suit
from rummy_v2.state import (
    MAX_WILDS_PER_MELD,
    NUM_PLAYERS,
    RUN_SIZE,
    SET_SIZE,
    DownPile,
    GameState,
    Phase,
    RoundRules,
    run_positions,
)

_BEAM = 10  # candidate melds considered of each kind


@lru_cache(maxsize=200_000)
def coverage(hand: tuple[Card, ...], rules: RoundRules) -> float:
    """How many cards of a complete go-down `hand` covers, best plan first.
    `hand` must be sorted (see `_key`) so equal hands share a cache entry."""
    wilds = sum(1 for c in hand if c.is_wild)
    cards = Counter(c for c in hand if not c.is_wild)
    ranks = Counter(c.rank for c in cards.elements())

    sets = sorted(((min(n, SET_SIZE), r) for r, n in ranks.items()), key=lambda t: -t[0])
    runs: list[tuple[int, Suit, int]] = []
    if rules.runs:
        spots = {(c.suit, p) for c in cards for p in run_positions(c)}
        for suit in Suit:
            for low in rules.positions:
                if low + RUN_SIZE - 1 in rules.positions:
                    n = sum((suit, low + i) in spots for i in range(RUN_SIZE))
                    if n:
                        runs.append((n, suit, low))
        runs.sort(key=lambda t: -t[0])

    best = 0.0

    def score(gaps: list[int]) -> float:
        left = wilds
        total = 0.0
        for gap in sorted(gaps):  # wilds finish the nearly complete melds first
            used = min(gap, MAX_WILDS_PER_MELD, left)
            left -= used
            total += used
            total += 0.5 if gap == used else 0.0  # a finished meld beats two halves
        return total

    def pick_sets(need: int, first: int, pool: Counter[Card], have: int, gaps: list[int]) -> None:
        nonlocal best
        if need == 0:
            best = max(best, have + score(gaps))
            return
        counts = Counter(c.rank for c in pool.elements())
        for k in range(first, min(len(sets), _BEAM)):
            n = min(counts[sets[k][1]], SET_SIZE)
            rest = +pool
            taken = 0
            for c in list(rest):
                while c.rank is sets[k][1] and rest[c] and taken < n:
                    rest[c] -= 1
                    taken += 1
            pick_sets(need - 1, k + 1, +rest, have + n, [*gaps, SET_SIZE - n])
        best = max(best, have + score([*gaps, *[SET_SIZE] * need]))

    def pick_runs(need: int, first: int, pool: Counter[Card], have: int, gaps: list[int]) -> None:
        if need == 0:
            pick_sets(rules.sets, 0, pool, have, gaps)
            return
        for k in range(first, min(len(runs), _BEAM)):
            _, suit, low = runs[k]
            rest = +pool
            n = 0
            for position in range(low, low + RUN_SIZE):
                rank = Rank.ACE if position in (1, 14) else Rank(position)
                card = Card(rank, suit)
                if rest[card]:
                    rest[card] -= 1
                    n += 1
            pick_runs(need - 1, k, +rest, have + n, [*gaps, RUN_SIZE - n])
        pick_sets(rules.sets, 0, pool, have, [*gaps, *[RUN_SIZE] * need])

    pick_runs(rules.runs, 0, cards, 0, [])
    return best


def _key(hand: tuple[Card, ...]) -> tuple[Card, ...]:
    return tuple(sorted(hand, key=str))


def _points(cards: tuple[Card, ...]) -> int:
    return sum(c.point_value for c in cards)


def _without(hand: tuple[Card, ...], card: Card) -> tuple[Card, ...]:
    i = hand.index(card)
    return hand[:i] + hand[i + 1 :]


def _lay_off(state: GameState, hand: tuple[Card, ...]) -> LayOff | None:
    if len(hand) < 2:
        return None
    piles: list[tuple[int, int, DownPile]] = [
        (s, k, pile)
        for s in range(NUM_PLAYERS)
        for k, pile in enumerate(state.players[s].down_piles)
    ]
    for card in sorted(hand, key=lambda c: c.is_wild):
        for s, k, pile in piles:
            for low in (False, True):
                if pile_accepts(pile, card, low, state.rules):
                    return LayOff(card, s, k, low)
    return None


def _best_discard(hand: tuple[Card, ...], rules: RoundRules) -> tuple[float, int, Card]:
    options = {}
    for c in hand:
        if c not in options:
            options[c] = (coverage(_key(_without(hand, c)), rules), c.point_value)
    card = max(options, key=lambda c: (options[c], str(c)))
    return (*options[card], card)


def _after_laying_off(state: GameState, action: GoDown, hand: tuple[Card, ...]) -> int:
    """Points left after going down this way, counting obvious lay-offs."""
    left = hand
    for card in (c for m in action.melds for c in m):
        left = _without(left, card)
    ranks = {m[0].rank for m in action.melds[: state.rules.sets] if not m[0].is_wild}
    piles = [pile for p in state.players for pile in p.down_piles]
    return _points(
        tuple(
            c
            for c in left
            if c.rank not in ranks
            and not any(pile_accepts(p, c, low, state.rules) for p in piles for low in (False, True))
        )
    )


def planner_action(state: GameState) -> Action:
    """Reads only the acting player's own hand and public information."""
    rules = state.rules
    top = state.top_discard
    seat = state.buy_offer_to if state.phase is Phase.BUY_CASCADE else state.active_player
    me = state.players[seat]
    if state.phase is Phase.POST_DRAW:
        if me.is_down:
            lay = _lay_off(state, me.hand)
            if lay is not None:
                return lay
            return Discard(max(me.hand, key=lambda c: (c.point_value, str(c))))
        options = list(go_down_options(me.hand, rules))
        if options:
            return min(options, key=lambda a: _after_laying_off(state, a, me.hand))
        return Discard(_best_discard(me.hand, rules)[2])

    if top is None:
        return DrawDeck()
    if me.is_down:
        useful = any(
            pile_accepts(pile, top, low, rules)
            for p in state.players
            for pile in p.down_piles
            for low in (False, True)
        )
        if state.phase is Phase.BUY_CASCADE:
            return PassBuy()
        return DrawDiscard() if useful else DrawDeck()
    gain = coverage(_key(me.hand + (top,)), rules) - coverage(_key(me.hand), rules)
    if state.phase is Phase.BUY_CASCADE:
        return Buy() if gain >= 1 and me.buys_used < rules.max_buys else PassBuy()
    return DrawDiscard() if gain >= 1 else DrawDeck()
