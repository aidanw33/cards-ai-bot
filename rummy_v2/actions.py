"""Action variants and legality checks for Speed Rummy.

`Action` is a tagged union of frozen dataclasses. The engine consumes them to
derive new states. `is_legal` and `legal_actions` are the public gating API.

Note on enumeration: `legal_actions` deliberately does NOT enumerate every
possible `GoDown` partition — the search space is combinatorial. Use
`find_any_go_down` for one round-1 go-down, or `go_down_options` to list the
sensible ones in any round.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Union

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


# --- Action variants ----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DrawDiscard:
    """Active player takes the top of the discard pile as their draw."""


@dataclass(frozen=True, slots=True)
class DrawDeck:
    """Active player commits to drawing from the deck. If the discard pile is
    non-empty, this triggers the buy cascade for non-active players first; the
    deck draw is forced after the cascade resolves."""


@dataclass(frozen=True, slots=True)
class Buy:
    """The current `buy_offer_to` player buys the top of the discard pile,
    incurring a penalty card from the deck."""


@dataclass(frozen=True, slots=True)
class PassBuy:
    """The current `buy_offer_to` player declines the top of the discard pile."""


@dataclass(frozen=True, slots=True)
class GoDown:
    """Active player lays down the round's melds: its sets, then its runs.

    A set is three cards of one rank in any order. A run is four suited cards
    listed low to high. Up to two wilds per meld; in a run, a wild stands for
    the position it is listed in."""

    melds: tuple[tuple[Card, ...], ...]


@dataclass(frozen=True, slots=True)
class LayOff:
    """Active player adds one card from their hand to an existing down pile.
    Only legal once the active player has gone down themselves. On a run the
    card joins the high end, or the low end if `at_low_end`."""

    card: Card
    target_player: int
    pile_index: int
    at_low_end: bool = False


@dataclass(frozen=True, slots=True)
class Discard:
    """Active player discards one card to end their turn."""

    card: Card


Action = Union[DrawDiscard, DrawDeck, Buy, PassBuy, GoDown, LayOff, Discard]


# --- Set / meld helpers -------------------------------------------------------


def is_valid_set(cards: tuple[Card, ...]) -> bool:
    """A valid set: SET_SIZE cards, ≤MAX_WILDS_PER_MELD wilds, and every
    non-wild card shares a rank."""
    if len(cards) != SET_SIZE:
        return False
    non_wilds = [c for c in cards if not c.is_wild]
    wilds = len(cards) - len(non_wilds)
    if wilds > MAX_WILDS_PER_MELD:
        return False
    if not non_wilds:
        return False  # all wilds — already excluded by max-wilds, but defensive
    rank = non_wilds[0].rank
    return all(c.rank is rank for c in non_wilds)


def set_rank(cards: tuple[Card, ...]) -> Rank:
    """Canonical rank of a (presumed valid) set."""
    for c in cards:
        if not c.is_wild:
            return c.rank
    raise ValueError("set has no non-wild card to determine rank")


def run_start(cards: tuple[Card, ...], rules: RoundRules) -> int | None:
    """Position of the first card if `cards` is a valid run, else None."""
    if len(cards) != RUN_SIZE:
        return None
    naturals = [(i, c) for i, c in enumerate(cards) if not c.is_wild]
    if len(cards) - len(naturals) > MAX_WILDS_PER_MELD:
        return None
    if len({c.suit for _, c in naturals}) != 1:
        return None
    for low in rules.positions:
        if low + RUN_SIZE - 1 not in rules.positions:
            break
        if all(low + i in run_positions(c) for i, c in naturals):
            return low
    return None


def pile_accepts(
    pile: DownPile, card: Card, at_low_end: bool, rules: RoundRules
) -> bool:
    """Can `card` be laid off on `pile` (for a run, at the given end)?"""
    if card.is_wild and pile.num_wilds >= MAX_WILDS_PER_MELD:
        return False
    if not pile.is_run:
        return not at_low_end and (card.is_wild or card.rank is pile.rank)
    position = pile.low - 1 if at_low_end else pile.high + 1
    if position not in rules.positions:
        return False
    return card.is_wild or (
        card.suit is pile.suit and position in run_positions(card)
    )


def _is_submultiset(needed: Counter[Card], available: Counter[Card]) -> bool:
    return all(available.get(card, 0) >= count for card, count in needed.items())


# --- Legality -----------------------------------------------------------------


def is_legal(state: GameState, action: Action) -> bool:
    """True iff `action` is a legal move from `state`."""
    if state.phase is Phase.ROUND_OVER:
        return False

    match action:
        case DrawDiscard():
            return (
                state.phase is Phase.AWAITING_DRAW and state.top_discard is not None
            )

        case DrawDeck():
            return state.phase is Phase.AWAITING_DRAW

        case Buy():
            if state.phase is not Phase.BUY_CASCADE:
                return False
            buyer = state.players[state.buy_offer_to]
            return (
                state.top_discard is not None
                and buyer.buys_used < state.rules.max_buys
            )

        case PassBuy():
            return state.phase is Phase.BUY_CASCADE

        case GoDown(melds=melds):
            if state.phase is not Phase.POST_DRAW:
                return False
            actor = state.players[state.active_player]
            if actor.is_down:
                return False
            rules = state.rules
            if len(melds) != rules.sets + rules.runs:
                return False
            if not all(is_valid_set(m) for m in melds[: rules.sets]):
                return False
            if any(run_start(m, rules) is None for m in melds[rules.sets :]):
                return False
            if len(actor.hand) < sum(rules.meld_sizes) + rules.must_discard_to_go_out:
                return False
            needed = Counter(c for m in melds for c in m)
            return _is_submultiset(needed, Counter(actor.hand))

        case LayOff(card=card, target_player=tp, pile_index=pi, at_low_end=low):
            if state.phase is not Phase.POST_DRAW:
                return False
            actor = state.players[state.active_player]
            if not actor.is_down:
                return False
            # Per RULES.md §7, the active player must always end their turn
            # with a discard — laying off the final card is not allowed.
            if len(actor.hand) < 2 and state.rules.must_discard_to_go_out:
                return False
            if not 0 <= tp < NUM_PLAYERS:
                return False
            target = state.players[tp]
            if not 0 <= pi < len(target.down_piles):
                return False
            if Counter(actor.hand).get(card, 0) < 1:
                return False
            return pile_accepts(target.down_piles[pi], card, low, state.rules)

        case Discard(card=card):
            if state.phase is not Phase.POST_DRAW:
                return False
            actor = state.players[state.active_player]
            return Counter(actor.hand).get(card, 0) >= 1

    return False


def legal_actions(state: GameState) -> list[Action]:
    """Enumerate the legal "simple" actions from `state` — i.e., all action
    types except `GoDown`. Use `find_any_go_down(actor.hand)` separately to
    decide whether going down is possible.

    Returns an empty list when the round is over.
    """
    if state.phase is Phase.ROUND_OVER:
        return []

    if state.phase is Phase.AWAITING_DRAW:
        actions: list[Action] = [DrawDeck()]
        if state.top_discard is not None:
            actions.append(DrawDiscard())
        return actions

    if state.phase is Phase.BUY_CASCADE:
        actions = [PassBuy()]
        if is_legal(state, Buy()):
            actions.append(Buy())
        return actions

    # POST_DRAW
    actor = state.players[state.active_player]
    actions = []
    hand_unique = set(actor.hand)

    if actor.is_down:
        for tp in range(NUM_PLAYERS):
            for pi in range(len(state.players[tp].down_piles)):
                for card in hand_unique:
                    for low in (False, True):
                        candidate: Action = LayOff(
                            card=card, target_player=tp, pile_index=pi, at_low_end=low
                        )
                        if is_legal(state, candidate):
                            actions.append(candidate)

    for card in hand_unique:
        actions.append(Discard(card=card))

    return actions


# --- Go-down search -----------------------------------------------------------


def find_any_go_down(hand: tuple[Card, ...]) -> GoDown | None:
    """Return one round-1 `GoDown` from `hand`, or None if no valid two-set
    partition exists. Deterministic for a given hand ordering.

    Strategy: group non-wilds by rank, count wilds, then try every assignment
    of (rank, non-wilds-used, wilds-used) for set 1 followed by set 2.
    """
    wilds: list[Card] = [c for c in hand if c.is_wild]
    by_rank: dict[Rank, list[Card]] = {}
    for c in hand:
        if not c.is_wild:
            by_rank.setdefault(c.rank, []).append(c)

    # For each rank, the set "shapes" available given how many non-wilds are
    # left for it (we may have to subtract some after picking set 1).
    def shapes(non_wilds_avail: int) -> list[tuple[int, int]]:
        """Return (n_non_wild, n_wild) pairs that can form a SET_SIZE meld."""
        options: list[tuple[int, int]] = []
        if non_wilds_avail >= 3:
            options.append((3, 0))
        if non_wilds_avail >= 2:
            options.append((2, 1))
        if non_wilds_avail >= 1:
            options.append((1, 2))
        return options

    total_wilds = len(wilds)

    for rank1, nw_list1 in by_rank.items():
        for nw1, w1 in shapes(len(nw_list1)):
            if w1 > total_wilds:
                continue
            wilds_after = total_wilds - w1
            remaining_of_r1 = len(nw_list1) - nw1

            for rank2, nw_list2 in by_rank.items():
                if rank2 is rank1:
                    avail2 = remaining_of_r1
                else:
                    avail2 = len(nw_list2)
                for nw2, w2 in shapes(avail2):
                    if w2 > wilds_after:
                        continue
                    set1 = tuple(nw_list1[:nw1] + wilds[:w1])
                    if rank2 is rank1:
                        set2_nw = nw_list1[nw1 : nw1 + nw2]
                    else:
                        set2_nw = nw_list2[:nw2]
                    set2 = tuple(set2_nw + wilds[w1 : w1 + w2])
                    return GoDown(melds=(set1, set2))
    return None


def go_down_options(hand: tuple[Card, ...], rules: RoundRules) -> Iterator[GoDown]:
    """Every way to go down from `hand` that differs in more than suits.

    A run may use a wild even where the hand has the natural card, because a set
    or another run may need that card. Which suits a set uses is not enumerated:
    cards with the fewest suited neighbours left in hand go first. If any legal
    go-down exists, at least one is listed.
    """
    if len(hand) < sum(rules.meld_sizes) + rules.must_discard_to_go_out:
        return
    wilds = [c for c in hand if c.is_wild]
    naturals = [c for c in hand if not c.is_wild]
    lows = [p for p in rules.positions if p + RUN_SIZE - 1 in rules.positions]
    run_keys = [(suit, low) for suit in Suit for low in lows]

    def fill(
        suit: Suit, position: int, size: int, pool: list[Card], w: int, allowed: int
    ) -> Iterator[tuple[tuple[Card, ...], list[Card], int]]:
        """Fill `size` positions, trying the natural card before a wild."""
        if size == 0:
            yield (), pool, w
            return
        card = next(
            (c for c in pool if c.suit is suit and position in run_positions(c)), None
        )
        if card is not None:
            rest = list(pool)
            rest.remove(card)
            for more, left, w_end in fill(suit, position + 1, size - 1, rest, w, allowed):
                yield (card, *more), left, w_end
        if w and allowed:
            wild = wilds[len(wilds) - w]
            for more, left, w_end in fill(
                suit, position + 1, size - 1, pool, w - 1, allowed - 1
            ):
                yield (wild, *more), left, w_end

    def runs(
        need: int, first: int, pool: list[Card], w: int
    ) -> Iterator[tuple[tuple[tuple[Card, ...], ...], list[Card], int]]:
        if need == 0:
            yield (), pool, w
            return
        for k in range(first, len(run_keys)):
            suit, low = run_keys[k]
            for meld, rest, w_left in fill(suit, low, RUN_SIZE, pool, w, MAX_WILDS_PER_MELD):
                for more, left, w_end in runs(need - 1, k, rest, w_left):
                    yield (meld, *more), left, w_end

    def sets(
        need: int, first: tuple[int, int], pool: list[Card], w: int
    ) -> Iterator[tuple[tuple[Card, ...], ...]]:
        if need == 0:
            yield ()
            return
        for rank in Rank:
            have = [c for c in pool if c.rank is rank]
            have.sort(key=lambda c: _neighbours(c, pool))
            for used in range(min(MAX_WILDS_PER_MELD, w) + 1):
                n = SET_SIZE - used
                if (rank.value, used) < first or len(have) < n:
                    continue
                rest = list(pool)
                for c in have[:n]:
                    rest.remove(c)
                at = len(wilds) - w
                meld = (*have[:n], *wilds[at : at + used])
                for more in sets(need - 1, (rank.value, used), rest, w - used):
                    yield (meld, *more)

    for run_melds, pool, w in runs(rules.runs, 0, naturals, len(wilds)):
        for set_melds in sets(rules.sets, (0, 0), pool, w):
            yield GoDown(melds=set_melds + run_melds)


def _neighbours(card: Card, pool: list[Card]) -> int:
    """How many cards in `pool` could share a run with `card`."""
    return sum(
        1
        for c in pool
        if c.suit is card.suit
        and any(
            0 < abs(p - q) < RUN_SIZE
            for p in run_positions(card)
            for q in run_positions(c)
        )
    )
