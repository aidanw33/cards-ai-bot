"""Tests for the hand-written expert and the arena that measures it."""

from __future__ import annotations

import dataclasses
import random

import pytest

from rummy_v2.actions import (
    Buy,
    Discard,
    DrawDeck,
    DrawDiscard,
    GoDown,
    LayOff,
    PassBuy,
    is_legal,
)
from rummy_v2.arena import Results, play_game, play_many
from rummy_v2.cards import Card, Rank, Suit
from rummy_v2.cli import parse_card
from rummy_v2.engine import apply_action
from rummy_v2.expert import Weights, expert_action, to_act, view
from rummy_v2.state import (
    DownPile,
    GameState,
    Phase,
    PlayerState,
    initial_state,
)


def cards(text: str) -> tuple[Card, ...]:
    out = tuple(parse_card(t) for t in text.split())
    assert None not in out
    return out  # type: ignore[return-value]


FILLER = cards("4H 6D 8C 9D TS JH QC KD AH 3S 5C")


def table(
    hand: str,
    phase: Phase,
    *,
    discard: str = "",
    piles: dict[int, tuple[DownPile, ...]] | None = None,
    seat: int = 0,
) -> GameState:
    """Seat `seat` must act and holds `hand`."""
    players = [
        PlayerState(hand=FILLER, down_piles=(piles or {}).get(i, ()), buys_used=0)
        for i in range(6)
    ]
    players[seat] = dataclasses.replace(players[seat], hand=cards(hand))
    return GameState(
        players=tuple(players),
        draw_pile=cards("4S 4D 6C 7H 9C TD"),
        discard_pile=cards(discard) if discard else (),
        active_player=1 if phase is Phase.BUY_CASCADE and seat != 1 else seat,
        phase=phase,
        buy_offer_to=seat,
    )


def pile(rank: Rank, text: str) -> DownPile:
    return DownPile(rank=rank, cards=cards(text))


def decide(state: GameState):  # type: ignore[no-untyped-def]
    action = expert_action(view(state))
    assert is_legal(state, action)
    return action


DOWN = {0: (pile(Rank.KING, "KS KH KD"), pile(Rank.FIVE, "5S 5H 5D"))}


def test_takes_a_discard_that_completes_a_set() -> None:
    state = table("7S 7H KS KH KD 4C 9H JD 3D 6S TC", Phase.AWAITING_DRAW, discard="7D")
    assert decide(state) == DrawDiscard()


def test_leaves_a_useless_discard() -> None:
    state = table("7S 7H KS KH 4C 4D 9H JD 3D 6S TC", Phase.AWAITING_DRAW, discard="QD")
    assert decide(state) == DrawDeck()


def test_buys_the_card_that_completes_a_set() -> None:
    state = table("7S 7H KS KH KD 4C 9H JD 3D 6S TC", Phase.BUY_CASCADE, discard="7D")
    assert decide(state) == Buy()


def test_never_buys_once_down() -> None:
    state = table("7S 9H", Phase.BUY_CASCADE, discard="KC", piles=DOWN)
    assert decide(state) == PassBuy()


def test_goes_down_with_the_sets_that_leave_least_behind() -> None:
    # The engine's helper would spend wilds on the first pair it meets.
    state = table("3S 3H JK QS QH QD KS KH KC 4H 9C 6D", Phase.POST_DRAW)
    action = decide(state)
    assert isinstance(action, GoDown)
    ranks = {c.rank for c in action.set1 + action.set2}
    assert ranks == {Rank.QUEEN, Rank.KING}


def test_lays_off_naturals_and_wilds_then_discards() -> None:
    state = table("KC JK 9H", Phase.POST_DRAW, piles=DOWN)
    rng = random.Random(0)
    kinds = []
    while state.phase is Phase.POST_DRAW:
        action = expert_action(view(state))
        kinds.append(type(action))
        state = apply_action(state, action, rng)
    assert kinds == [LayOff, LayOff, Discard]
    assert state.round_winner == 0


def test_keeps_pairs_when_discarding() -> None:
    state = table("7S 7H KS KH 4C 4D 9H 9C JD", Phase.POST_DRAW)
    assert decide(state) == Discard(cards("JD")[0])


def test_view_hides_other_hands_and_draw_order() -> None:
    a = table("7S 7H KS KH 4C 4D 9H JD 3D 6S TC", Phase.AWAITING_DRAW, discard="QD")
    swapped = tuple(
        p if i == 0 else dataclasses.replace(p, hand=FILLER[::-1][:10] + cards("2H"))
        for i, p in enumerate(a.players)
    )
    b = dataclasses.replace(a, players=swapped, draw_pile=a.draw_pile[::-1])
    assert view(a) == view(b)


def test_expert_only_plays_legal_moves_to_the_end() -> None:
    for seed in range(20):
        rng = random.Random(seed)
        state = initial_state(rng)
        for _ in range(3000):
            if state.phase is Phase.ROUND_OVER:
                break
            action = expert_action(view(state))
            assert is_legal(state, action), (to_act(state), action)
            state = apply_action(state, action, rng)
        assert state.phase is Phase.ROUND_OVER


def test_games_are_reproducible() -> None:
    players = [Weights(), "structured", "greedy", "progress", Weights(), "structured"]
    a, b = play_game(players, 5, 2), play_game(players, 5, 2)
    assert a is not None and a == b


def test_expert_beats_structured() -> None:
    margin, se = play_many([Weights()] + ["structured"] * 5, 400, seed=123).margin(0)
    assert margin > 2 * se


def test_results_maths() -> None:
    r = Results([(0, 10, 10, 10, 10, 10)] * 3 + [(20, 0, 10, 10, 10, 10)] * 3, [0] * 3 + [1] * 3, 0)
    assert r.mean_score(0) == 10
    assert r.win_rate(1) == 0.5
    assert r.margin(0)[0] == pytest.approx(-1.0)  # +10 and -12
    assert r.match_win_rate(1) == 1.0  # totals 60, 30, 60, ...


def test_play_many_needs_six_players() -> None:
    with pytest.raises(ValueError, match="6 players"):
        play_many(["structured"], 1)
