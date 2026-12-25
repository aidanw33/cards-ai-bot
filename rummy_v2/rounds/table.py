"""Play the six-round network's actions on the reference Python engine.

Mirrors sim.cpp: same action numbers, masks, observations and automatic
lay-offs. `tests/test_rounds_sim.py` holds the two together.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

import numpy as np

from rummy_v2.actions import (
    Action,
    Buy,
    Discard,
    DrawDeck,
    DrawDiscard,
    GoDown,
    LayOff,
    PassBuy,
    is_legal,
    pile_accepts,
)
from rummy_v2.cards import Card, build_deck
from rummy_v2.engine import apply_action
from rummy_v2.rounds.layout import (
    ACT_BUY,
    ACT_DECK,
    ACT_DISCARD,
    ACT_PASS,
    ACT_RUN,
    ACT_SET,
    ACT_TAKE,
    CARD_FEATURES,
    EXTRA_PER_CARD,
    EXTRA_SIZE,
    GLOBAL_FEATURES,
    NUM_ACTIONS,
    NUM_CARDS,
    NUM_RUNS,
    NUM_SETS,
    OBS_SIZE,
    RANK_PART,
    SUITS,
    card_id,
    example_card,
    natural,
)
from rummy_v2.state import (
    MAX_WILDS_PER_MELD,
    NUM_PLAYERS,
    ROUNDS,
    RUN_SIZE,
    SET_SIZE,
    DownPile,
    GameState,
    Phase,
    RoundRules,
    initial_state,
)

_COPIES = np.zeros(NUM_CARDS, dtype=np.int64)
_POINTS = np.zeros(NUM_CARDS, dtype=np.int64)
for _card in build_deck():
    _COPIES[card_id(_card)] += 1
    _POINTS[card_id(_card)] = _card.point_value


def counts(cards: Sequence[Card]) -> np.ndarray:
    out = np.zeros(NUM_CARDS, dtype=np.int64)
    for c in cards:
        out[card_id(c)] += 1
    return out


def _at(suit: int, position: int) -> int:
    return natural(suit, 14 if position == 1 else position)


def run_cards(hand: np.ndarray, rules: RoundRules, run: int) -> list[int] | None:
    """Card ids, low to high, for run action `run`; None if it cannot be made."""
    suit, low = run // 11, run % 11 + 1
    if low not in rules.positions or low + RUN_SIZE - 1 not in rules.positions:
        return None
    ids = [_at(suit, low + i) for i in range(RUN_SIZE)]
    ids = [c if hand[c] else 0 for c in ids]
    wilds = ids.count(0)
    return ids if wilds <= min(MAX_WILDS_PER_MELD, hand[0]) else None


def _neighbours(hand: np.ndarray, cid: int) -> int:
    suit, rank = divmod(cid - 1, 13)
    total = 0
    for other in range(13):
        gap = abs(other - rank)
        if 12 in (other, rank) and other != rank:
            gap = min(gap, min(other, rank) + 1)  # an ace also sits below the two
        if 0 < gap < RUN_SIZE:
            total += int(hand[1 + 13 * suit + other])
    return total


def set_cards(hand: np.ndarray, choice: int) -> list[int] | None:
    """Card ids for set action `choice`, using cards with few suited neighbours."""
    rank, wilds = divmod(choice, 3)
    ids = [1 + 13 * s + rank for s in range(4) for _ in range(hand[1 + 13 * s + rank])]
    if len(ids) < SET_SIZE - wilds or hand[0] < wilds:
        return None
    ids.sort(key=lambda c: (_neighbours(hand, c), c))
    return ids[: SET_SIZE - wilds] + [0] * wilds


def _minus(hand: np.ndarray, ids: list[int]) -> np.ndarray:
    out = hand.copy()
    for c in ids:
        out[c] -= 1
    return out


def _fits(hand: np.ndarray, rules: RoundRules, runs: int, sets: int, first: int) -> bool:
    """Can `runs` more runs (numbered `first` or later) and then `sets` sets be
    made from `hand`?"""
    if runs == 0:
        return _fits_sets(hand, sets, 0)
    return any(
        (ids := run_cards(hand, rules, m))
        and _fits(_minus(hand, ids), rules, runs - 1, sets, m)
        for m in range(first, NUM_RUNS)
    )


def _fits_sets(hand: np.ndarray, sets: int, first: int) -> bool:
    if sets == 0:
        return True
    return any(
        (ids := set_cards(hand, m)) and _fits_sets(_minus(hand, ids), sets - 1, m)
        for m in range(first, NUM_SETS)
    )


class RoundTable:
    """One round in progress, plus the public history the network sees."""

    def __init__(
        self,
        rng: random.Random,
        round_index: int = 0,
        totals: Sequence[int] = (0,) * NUM_PLAYERS,
        rules: Sequence[RoundRules] = ROUNDS,
        state: GameState | None = None,
    ) -> None:
        self.rng = rng
        self.round_index = round_index
        self.totals = tuple(totals)
        self.state = state or initial_state(
            rng, dealer=(round_index - 1) % NUM_PLAYERS, rules=rules[round_index]
        )
        self.known = np.zeros((NUM_PLAYERS, NUM_CARDS), dtype=np.int64)
        self.tossed = np.zeros((NUM_PLAYERS, NUM_CARDS), dtype=np.int64)
        self.discards = 0
        self.runs: list[int] = []  # melds picked so far in an unfinished go-down
        self.sets: list[int] = []

    @property
    def rules(self) -> RoundRules:
        return self.state.rules

    @property
    def over(self) -> bool:
        return self.state.phase is Phase.ROUND_OVER

    @property
    def laying(self) -> bool:
        return bool(self.runs or self.sets)

    @property
    def seat(self) -> int:
        s = self.state
        return s.buy_offer_to if s.phase is Phase.BUY_CASCADE else s.active_player

    # -- engine actions --------------------------------------------------------

    def apply(self, action: Action) -> None:
        """Apply any engine action, keeping the public history up to date."""
        seat, before = self.seat, self.state
        self.state = apply_action(before, action, self.rng)
        if isinstance(action, (DrawDiscard, Buy)):
            assert before.top_discard is not None
            self.known[seat, card_id(before.top_discard)] += 1
        elif isinstance(action, (Discard, LayOff)):
            self._forget(seat, action.card)
            if isinstance(action, Discard):
                self.tossed[seat, card_id(action.card)] += 1
                self.discards += 1
        elif isinstance(action, GoDown):
            for c in (c for meld in action.melds for c in meld):
                self._forget(seat, c)
        self.runs, self.sets = [], []

    def _forget(self, seat: int, card: Card) -> None:
        c = card_id(card)
        self.known[seat, c] = max(0, self.known[seat, c] - 1)

    def lay_off_all(self) -> None:
        while (lay := self.next_lay_off()) is not None:
            self.apply(lay)

    def next_lay_off(self) -> LayOff | None:
        """The simulator's next automatic lay-off: naturals first, then wilds,
        preferring a wild that lets one of our naturals follow it."""
        s = self.state
        me = s.active_player
        if s.phase is not Phase.POST_DRAW or not s.players[me].is_down:
            return None
        hand = sorted(s.players[me].hand, key=card_id)
        if len(hand) <= s.rules.must_discard_to_go_out:
            return None
        for seat in range(NUM_PLAYERS):
            for k, pile in enumerate(s.players[seat].down_piles):
                for low in (True, False):
                    for card in hand:
                        if not card.is_wild and pile_accepts(pile, card, low, s.rules):
                            return LayOff(card, seat, k, low)
        wild = next((c for c in hand if c.is_wild), None)
        if wild is None:
            return None
        fallback = None
        for i in range(NUM_PLAYERS):
            seat = (me + i) % NUM_PLAYERS
            for k, pile in enumerate(s.players[seat].down_piles):
                for low in (False, True):
                    if not pile_accepts(pile, wild, low, s.rules):
                        continue
                    lay = LayOff(wild, seat, k, low)
                    if pile.is_run and self._follows(pile, low, hand):
                        return lay
                    fallback = fallback or lay
        return fallback

    def _follows(self, pile: DownPile, low: bool, hand: list[Card]) -> bool:
        position = pile.low - 2 if low else pile.high + 2
        if position not in self.rules.positions or pile.suit is None:
            return False
        want = _at(SUITS.index(pile.suit), position)
        return any(card_id(c) == want for c in hand)

    # -- network actions -------------------------------------------------------

    def play(self, act: int) -> None:
        """Apply a network action, then every lay-off it makes possible."""
        if not self.mask()[act]:
            raise ValueError(f"illegal network action {act}")
        if act >= ACT_SET:
            self.pick(act)
            if len(self.runs) < self.rules.runs or len(self.sets) < self.rules.sets:
                return
            self.apply(self._go_down())
        elif act >= ACT_DISCARD:
            hand = self.state.players[self.state.active_player].hand
            self.apply(Discard(next(c for c in hand if card_id(c) == act - ACT_DISCARD)))
        else:
            simple: dict[int, Action] = {
                ACT_DECK: DrawDeck(), ACT_TAKE: DrawDiscard(),
                ACT_BUY: Buy(), ACT_PASS: PassBuy(),
            }
            self.apply(simple[act])
        self.lay_off_all()

    def pick(self, act: int) -> None:
        """Choose one meld of a go-down without laying anything yet."""
        if act >= ACT_RUN:
            self.runs.append(act - ACT_RUN)
        else:
            self.sets.append(act - ACT_SET)

    def points_left(self) -> int:
        """Points in hand once the melds picked so far are laid."""
        return int(self._picked()[2] @ _POINTS)

    def _picked(self) -> tuple[list[list[int]], list[list[int]], np.ndarray]:
        """Card ids of the melds picked so far, and what is left in hand."""
        hand = counts(self.state.players[self.state.active_player].hand)
        runs, sets = [], []
        for m in self.runs:
            ids = run_cards(hand, self.rules, m)
            assert ids is not None
            runs.append(ids)
            hand = _minus(hand, ids)
        for m in self.sets:
            ids = set_cards(hand, m)
            assert ids is not None
            sets.append(ids)
            hand = _minus(hand, ids)
        return runs, sets, hand

    def _go_down(self) -> GoDown:
        runs, sets, _ = self._picked()
        pool = list(self.state.players[self.state.active_player].hand)

        def pull(c: int) -> Card:
            return pool.pop(next(i for i, card in enumerate(pool) if card_id(card) == c))

        return GoDown(tuple(tuple(pull(c) for c in ids) for ids in sets + runs))

    def mask(self) -> np.ndarray:
        s, rules = self.state, self.rules
        mask = np.zeros(NUM_ACTIONS, dtype=np.bool_)
        if s.phase is Phase.AWAITING_DRAW:
            mask[ACT_DECK] = True
            mask[ACT_TAKE] = bool(s.discard_pile)
        elif s.phase is Phase.BUY_CASCADE:
            mask[ACT_PASS] = True
            mask[ACT_BUY] = is_legal(s, Buy())
        elif s.phase is Phase.POST_DRAW:
            me = s.players[s.active_player]
            hand = self._picked()[2]
            if not self.laying:
                mask[ACT_DISCARD : ACT_DISCARD + NUM_CARDS] = hand > 0
                need = sum(rules.meld_sizes) + rules.must_discard_to_go_out
                if me.is_down or len(me.hand) < need:
                    return mask
            runs_left = rules.runs - len(self.runs)
            sets_left = rules.sets - len(self.sets)
            if runs_left:
                for m in range(self.runs[-1] if self.runs else 0, NUM_RUNS):
                    ids = run_cards(hand, rules, m)
                    if ids and _fits(_minus(hand, ids), rules, runs_left - 1, sets_left, m):
                        mask[ACT_RUN + m] = True
            else:
                for m in range(self.sets[-1] if self.sets else 0, NUM_SETS):
                    ids = set_cards(hand, m)
                    if ids and _fits_sets(_minus(hand, ids), sets_left - 1, m):
                        mask[ACT_SET + m] = True
        return mask

    def observe(self) -> np.ndarray:
        """What the player to act knows. See `encode` in sim.cpp."""
        s, rules, v = self.state, self.rules, self.seat
        me = s.players[v]
        others = [(v + i) % NUM_PLAYERS for i in range(1, NUM_PLAYERS)]
        hand = self._picked()[2] if self.laying else counts(me.hand)
        hidden = counts(s.draw_pile)
        for o in others:
            hidden += counts(s.players[o].hand)

        cards = np.zeros((NUM_CARDS, CARD_FEATURES), dtype=np.int64)
        cards[:, 0] = hand
        cards[:, 1] = hidden
        for i in (1, 2):
            if len(s.discard_pile) >= i:
                cards[card_id(s.discard_pile[-i]), 1 + i] = 1
        open_ranks = np.zeros(RANK_PART, dtype=np.int64)
        piles = [pile for p in s.players for pile in p.down_piles]
        for pile in piles:
            if not pile.is_run:
                open_ranks[pile.rank.value - 2] = 1
        for c in range(NUM_CARDS):
            if _COPIES[c]:
                cards[c, 4] = any(
                    pile_accepts(pile, example_card(c), low, rules)
                    for pile in piles
                    for low in (False, True)
                )
        slots = sum(MAX_WILDS_PER_MELD - pile.num_wilds for pile in piles)
        cards[0, 4] = slots > 0
        known = self.known.copy()
        if self.laying:  # picked cards already count as gone
            for c in range(NUM_CARDS):
                gone = int(counts(me.hand)[c] - hand[c])
                known[v, c] = max(0, known[v, c] - gone)
        cards[:, 5:10] = known[others].T
        cards[:, 10:15] = self.tossed[others].T

        g = np.zeros(GLOBAL_FEATURES, dtype=np.int64)
        playing = s.phase is Phase.POST_DRAW
        g[0] = s.phase is Phase.AWAITING_DRAW
        g[1] = s.phase is Phase.BUY_CASCADE
        g[2] = playing and not self.laying
        g[3] = playing and self.laying
        g[4 + self.round_index] = 1
        g[10] = 0 if me.is_down else rules.sets - len(self.sets) * self.laying
        g[11] = 0 if me.is_down else rules.runs - len(self.runs) * self.laying
        g[12] = me.is_down
        g[13] = rules.max_buys - me.buys_used
        g[14] = hand.sum()
        g[15] = min(127, int(hand @ _POINTS) // 5)
        g[16] = len(s.draw_pile)
        g[17] = len(s.discard_pile)
        g[18] = min(self.discards, 120)
        g[19:24] = [len(s.players[o].hand) for o in others]
        g[24:29] = [s.players[o].is_down for o in others]
        g[29:34] = [rules.max_buys - s.players[o].buys_used for o in others]
        g[34:39] = [o == s.active_player for o in others]
        # Points are multiples of 5, so this division is exact.
        lead = [(self.totals[o] - self.totals[v]) // 5 for o in others]
        g[39:44] = np.clip(lead, -127, 127)
        g[44] = g[24:29].sum()
        g[45] = g[19:24].min()
        g[46] = v == s.active_player
        g[47] = sum(self.totals[o] < self.totals[v] for o in others)
        g[48] = slots
        g[49] = rules.must_discard_to_go_out
        out = np.concatenate([cards.ravel(), open_ranks, g]).astype(np.int8)
        assert out.shape == (OBS_SIZE,)
        return out

    def hidden_hands(self) -> np.ndarray:
        """Opponents' true hands, laid out like the simulator's `extra`."""
        out = np.zeros((NUM_CARDS, EXTRA_PER_CARD), dtype=np.int8)
        for i in range(1, NUM_PLAYERS):
            out[:, i - 1] = counts(self.state.players[(self.seat + i) % NUM_PLAYERS].hand)
        return out.reshape(EXTRA_SIZE)
