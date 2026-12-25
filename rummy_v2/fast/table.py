"""Play the network's action space on the reference Python engine.

`Table` wraps a `GameState` and remembers the public history the network uses
(who picked up what, who threw away what). Its `observe` and `mask` match the
C++ simulator exactly, so a model trained there plays real games here.
"""

from __future__ import annotations

import random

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
)
from rummy_v2.cards import Card, build_deck
from rummy_v2.engine import apply_action
from rummy_v2.env import card_to_rank_idx
from rummy_v2.fast.layout import (
    ACT_BUY,
    ACT_DECK,
    ACT_DISCARD,
    ACT_MELD,
    ACT_PASS,
    ACT_TAKE,
    EXTRA_PER_RANK,
    EXTRA_SIZE,
    GLOBAL_FEATURES,
    NUM_ACTIONS,
    NUM_BUCKETS,
    NUM_MELDS,
    OBS_SIZE,
    RANK_FEATURES,
)
from rummy_v2.state import (
    MAX_BUYS_PER_ROUND,
    MAX_WILDS_PER_MELD,
    NUM_PLAYERS,
    GameState,
    Phase,
    initial_state,
)

_COPIES = np.zeros(NUM_BUCKETS, dtype=np.int64)
_POINTS = np.zeros(NUM_BUCKETS, dtype=np.int64)
for _card in build_deck():
    _COPIES[card_to_rank_idx(_card)] += 1
    _POINTS[card_to_rank_idx(_card)] = _card.point_value


def counts(cards: tuple[Card, ...]) -> np.ndarray:
    out = np.zeros(NUM_BUCKETS, dtype=np.int64)
    for c in cards:
        out[card_to_rank_idx(c)] += 1
    return out


def _fits(hand: np.ndarray, meld: int) -> bool:
    wilds = meld % 3
    return bool(hand[meld // 3 + 1] >= 3 - wilds and hand[0] >= wilds)


def _without(hand: np.ndarray, meld: int) -> np.ndarray:
    out = hand.copy()
    out[meld // 3 + 1] -= 3 - meld % 3
    out[0] -= meld % 3
    return out


class Table:
    def __init__(self, rng: random.Random, state: GameState | None = None) -> None:
        self.rng = rng
        self.state = state if state is not None else initial_state(rng)
        self.known = np.zeros((NUM_PLAYERS, NUM_BUCKETS), dtype=np.int64)
        self.tossed = np.zeros((NUM_PLAYERS, NUM_BUCKETS), dtype=np.int64)
        self.discards = 0
        self.pending: int | None = None  # first set of an unfinished go-down

    @property
    def over(self) -> bool:
        return self.state.phase is Phase.ROUND_OVER

    @property
    def seat(self) -> int:
        """The seat that must act next."""
        s = self.state
        return s.buy_offer_to if s.phase is Phase.BUY_CASCADE else s.active_player

    # -- engine actions --------------------------------------------------------

    def apply(self, action: Action) -> None:
        """Apply any engine action, keeping the public history up to date."""
        seat = self.seat
        before = self.state
        after = apply_action(before, action, self.rng)
        if isinstance(action, (DrawDiscard, Buy)):
            assert before.top_discard is not None
            self.known[seat, card_to_rank_idx(before.top_discard)] += 1
        elif isinstance(action, Discard):
            self._forget(seat, action.card)
            self.tossed[seat, card_to_rank_idx(action.card)] += 1
            self.discards += 1
        elif isinstance(action, LayOff):
            self._forget(seat, action.card)
        elif isinstance(action, GoDown):
            for c in action.set1 + action.set2:
                self._forget(seat, c)
        self.pending = None
        self.state = after

    def _forget(self, seat: int, card: Card) -> None:
        b = card_to_rank_idx(card)
        self.known[seat, b] = max(0, self.known[seat, b] - 1)

    def next_lay_off(self) -> LayOff | None:
        """A lay-off the active player can make now, in the simulator's order:
        naturals seat by seat, then wilds starting from the player's own sets."""
        s = self.state
        if s.phase is not Phase.POST_DRAW or not s.players[s.active_player].is_down:
            return None
        hand = s.players[s.active_player].hand
        for wild in (False, True):
            for i in range(NUM_PLAYERS):
                seat = (s.active_player + i) % NUM_PLAYERS if wild else i
                for k in range(len(s.players[seat].down_piles)):
                    for card in hand:
                        action = LayOff(card=card, target_player=seat, pile_index=k)
                        if card.is_wild is wild and is_legal(s, action):
                            return action
        return None

    # -- network actions -------------------------------------------------------

    def play(self, act: int) -> None:
        """Apply a network action, then every lay-off it makes possible."""
        if not self.mask()[act]:
            raise ValueError(f"illegal network action {act}")
        if act >= ACT_MELD and self.pending is None:
            self.pending = act - ACT_MELD
            return
        self.apply(self.to_engine(act))
        self.lay_off_all()

    def lay_off_all(self) -> None:
        while (lay := self.next_lay_off()) is not None:
            self.apply(lay)

    def to_engine(self, act: int) -> Action:
        if act == ACT_DECK:
            return DrawDeck()
        if act == ACT_TAKE:
            return DrawDiscard()
        if act == ACT_BUY:
            return Buy()
        if act == ACT_PASS:
            return PassBuy()
        hand = list(self.state.players[self.state.active_player].hand)
        if act < ACT_MELD:
            return Discard(self._pull(hand, act - ACT_DISCARD))
        assert self.pending is not None
        sets = [
            tuple(
                self._pull(hand, meld // 3 + 1 if i < 3 - meld % 3 else 0)
                for i in range(3)
            )
            for meld in (self.pending, act - ACT_MELD)
        ]
        return GoDown(set1=sets[0], set2=sets[1])  # type: ignore[arg-type]

    @staticmethod
    def _pull(hand: list[Card], bucket: int) -> Card:
        for i, c in enumerate(hand):
            if card_to_rank_idx(c) == bucket:
                return hand.pop(i)
        raise ValueError(f"no card of bucket {bucket} in hand")

    def mask(self) -> np.ndarray:
        s = self.state
        mask = np.zeros(NUM_ACTIONS, dtype=np.bool_)
        if s.phase is Phase.AWAITING_DRAW:
            mask[ACT_DECK] = True
            mask[ACT_TAKE] = bool(s.discard_pile)
        elif s.phase is Phase.BUY_CASCADE:
            mask[ACT_PASS] = True
            mask[ACT_BUY] = is_legal(s, Buy())
        elif s.phase is Phase.POST_DRAW:
            player = s.players[s.active_player]
            hand = counts(player.hand)
            if self.pending is not None:
                rest = _without(hand, self.pending)
                for m in range(self.pending, NUM_MELDS):
                    mask[ACT_MELD + m] = _fits(rest, m)
                return mask
            mask[ACT_DISCARD : ACT_DISCARD + NUM_BUCKETS] = hand > 0
            if not player.is_down:
                for m in range(NUM_MELDS):
                    if _fits(hand, m):
                        rest = _without(hand, m)
                        mask[ACT_MELD + m] = any(
                            _fits(rest, k) for k in range(m, NUM_MELDS)
                        )
        return mask

    def observe(self) -> np.ndarray:
        """What the player to act knows. See `encode` in sim.cpp."""
        s = self.state
        v = self.seat
        me = s.players[v]
        others = [(v + i) % NUM_PLAYERS for i in range(1, NUM_PLAYERS)]
        hand = counts(me.hand)
        in_discard = counts(s.discard_pile)
        tabled = np.zeros(NUM_BUCKETS, dtype=np.int64)
        open_ranks = np.zeros(NUM_BUCKETS, dtype=np.int64)
        for p in s.players:
            for pile in p.down_piles:
                tabled += counts(pile.cards)
                open_ranks[pile.rank.value - 1] = 1
                open_ranks[0] += MAX_WILDS_PER_MELD - pile.num_wilds

        rank = np.zeros((NUM_BUCKETS, RANK_FEATURES), dtype=np.int64)
        rank[:, 0] = hand
        rank[:, 1] = _COPIES - hand - in_discard - tabled
        for i in (1, 2):
            if len(s.discard_pile) >= i:
                rank[card_to_rank_idx(s.discard_pile[-i]), 1 + i] = 1
        rank[:, 4] = in_discard
        rank[:, 5] = open_ranks
        rank[:, 6] = _POINTS // 5
        rank[:, 7] = _COPIES
        rank[0, 8] = 1
        if self.pending is not None:
            rank[0, 9] = self.pending % 3
            rank[self.pending // 3 + 1, 9] = 3 - self.pending % 3
        rank[:, 10:15] = self.known[others].T
        rank[:, 15:20] = self.tossed[others].T

        g = np.zeros(GLOBAL_FEATURES, dtype=np.int64)
        g[0] = s.phase is Phase.AWAITING_DRAW
        g[1] = s.phase is Phase.BUY_CASCADE
        g[2] = s.phase is Phase.POST_DRAW and self.pending is None
        g[3] = s.phase is Phase.POST_DRAW and self.pending is not None
        g[4] = me.is_down
        g[5] = me.buys_used
        g[6] = len(me.hand)
        g[7] = int(hand @ _POINTS) // 5
        g[8] = len(s.draw_pile)
        g[9] = len(s.discard_pile)
        g[10] = min(self.discards, 120)
        g[11:16] = [len(s.players[o].hand) for o in others]
        g[16:21] = [s.players[o].is_down for o in others]
        g[21:26] = [s.players[o].buys_used for o in others]
        g[26:31] = [o == s.active_player for o in others]
        g[31] = g[16:21].sum()
        g[32] = g[11:16].min()
        g[33] = v == s.active_player

        out = np.concatenate([rank.ravel(), g]).astype(np.int8)
        assert out.shape == (OBS_SIZE,)
        return out

    def hidden_hands(self) -> np.ndarray:
        """Opponents' true hands, laid out like the simulator's `extra`."""
        v = self.seat
        out = np.zeros((NUM_BUCKETS, EXTRA_PER_RANK), dtype=np.int8)
        for i in range(1, NUM_PLAYERS):
            out[:, i - 1] = counts(self.state.players[(v + i) % NUM_PLAYERS].hand)
        return out.reshape(EXTRA_SIZE)


assert MAX_BUYS_PER_ROUND == 3  # sim.cpp and GLOBAL_SCALE assume this
