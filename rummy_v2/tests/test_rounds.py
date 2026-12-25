"""Runs, the goals for rounds 2 to 6, and full six-round games."""

from __future__ import annotations

import dataclasses
import random
from itertools import permutations

import pytest

from rummy_v2.actions import (
    Discard,
    GoDown,
    LayOff,
    go_down_options,
    is_legal,
    legal_actions,
    run_start,
)
from rummy_v2.cards import Card, Rank, Suit, build_deck
from rummy_v2.cli import parse_card
from rummy_v2.engine import apply_action
from rummy_v2.match import MatchResult, planner_policy, play_match
from rummy_v2.planner import planner_action
from rummy_v2.state import (
    ROUNDS,
    DownPile,
    GameState,
    Phase,
    PlayerState,
    RoundRules,
    initial_state,
)

RNG = random.Random(0)


def cards(text: str) -> tuple[Card, ...]:
    out = tuple(parse_card(t) for t in text.split())
    assert None not in out, text
    return out  # type: ignore[return-value]


def post_draw(
    hand: str, rules: RoundRules, piles: tuple[DownPile, ...] = (), down: bool = False
) -> GameState:
    """Seat 0 to act; `piles` belong to seat 0 if `down`, else to seat 1."""
    empty = PlayerState(hand=cards("9D 4C"), down_piles=(), buys_used=0)
    players = [PlayerState(cards(hand), piles if down else (), 0)] + [empty] * 5
    if not down:
        players[1] = dataclasses.replace(empty, down_piles=piles)
    return GameState(
        players=tuple(players),
        draw_pile=cards("3S 3H 3D"),
        discard_pile=(),
        active_player=0,
        phase=Phase.POST_DRAW,
        buy_offer_to=0,
        rules=rules,
    )


def test_goals_match_the_rules() -> None:
    assert [(r.sets, r.runs) for r in ROUNDS] == [(2, 0), (1, 1), (0, 2), (2, 1), (1, 2), (0, 3)]


@pytest.mark.parametrize(
    ("text", "low"),
    [
        ("5H 6H 7H 8H", 5),
        ("5H JK 7H 8H", 5),
        ("JK 2S 7H 8H", 5),  # a black 2 is wild even in a run
        ("2H 3H 4H 5H", 2),  # a red 2 is just a 2
        ("AH 2H 3H 4H", 1),
        ("JH QH KH AH", 11),
        ("5H 6H 7D 8H", None),  # not suited
        ("5H 7H 6H 8H", None),  # out of order
        ("QH KH AH 2H", None),  # no wrapping round
        ("JK JK 2C 8H", None),  # three wilds
        ("5H 6H 7H", None),
        ("KH AH JK JK", None),  # nothing above an ace
    ],
)
def test_run_start(text: str, low: int | None) -> None:
    assert run_start(cards(text), ROUNDS[1]) == low


def test_ace_settings() -> None:
    low, high = cards("AH 2H 3H 4H"), cards("JH QH KH AH")
    only_high = RoundRules(3, 0, 2, ace_low=False)
    only_low = RoundRules(3, 0, 2, ace_high=False)
    assert run_start(low, only_high) is None and run_start(high, only_high) == 11
    assert run_start(low, only_low) == 1 and run_start(high, only_low) is None


def test_go_down_needs_the_right_melds_in_order() -> None:
    state = post_draw("9S 9H 9C 5H 6H 7H 8H KD", ROUNDS[1])
    nines, run = cards("9S 9H 9C"), cards("5H 6H 7H 8H")
    assert is_legal(state, GoDown((nines, run)))
    assert not is_legal(state, GoDown((run, nines)))
    assert not is_legal(state, GoDown((nines,)))
    assert not is_legal(state, GoDown((nines, cards("5H 6H 7H JK"))))  # no joker held
    after = apply_action(state, GoDown((nines, run)), RNG)
    set_pile, run_pile = after.players[0].down_piles
    assert not set_pile.is_run and set_pile.rank is Rank.NINE
    assert (run_pile.suit, run_pile.low, run_pile.high) == (Suit.HEARTS, 5, 8)
    assert after.players[0].hand == cards("KD")


def test_lay_offs_extend_both_ends_of_a_run() -> None:
    run = DownPile(Rank.SIX, cards("6H 7H 8H 9H"), Suit.HEARTS, 6)
    state = post_draw("5H TH TD JK 5C", ROUNDS[1], (run,), down=True)
    legal = {(str(a.card), a.at_low_end) for a in legal_actions(state) if isinstance(a, LayOff)}
    assert legal == {("5H", True), ("TH", False), ("JK", True), ("JK", False)}
    state = apply_action(state, LayOff(cards("5H")[0], 0, 0, at_low_end=True), RNG)
    state = apply_action(state, LayOff(cards("JK")[0], 0, 0), RNG)
    pile = state.players[0].down_piles[0]
    assert (pile.low, pile.high, pile.rank) == (5, 10, Rank.FIVE)
    assert " ".join(map(str, pile.cards)) == "5H 6H 7H 8H 9H JK"
    assert not is_legal(state, LayOff(cards("TH")[0], 0, 0))  # the joker is the ten


def test_run_stops_at_aces_and_two_wilds() -> None:
    high = DownPile(Rank.JACK, cards("JH QH KH AH"), Suit.HEARTS, 11)
    wild = DownPile(Rank.FOUR, cards("JK JK 6H 7H"), Suit.HEARTS, 4)
    state = post_draw("JK 2H TH 3H 5C", ROUNDS[2], (high, wild), down=True)
    lay = lambda c, k, low: is_legal(state, LayOff(cards(c)[0], 0, k, low))  # noqa: E731
    assert not lay("2H", 0, False) and not lay("JK", 0, False)
    assert lay("TH", 0, True) and lay("JK", 0, True)
    assert not lay("JK", 1, False) and not lay("JK", 1, True)
    assert lay("3H", 1, True)


def test_round_six_needs_a_thirteenth_card_unless_the_rule_is_relaxed() -> None:
    runs = "3H 4H 5H 6H 7S 8S 9S TS JD QD KD AD"
    melds = GoDown((cards("3H 4H 5H 6H"), cards("7S 8S 9S TS"), cards("JD QD KD AD")))
    assert not is_legal(post_draw(runs, ROUNDS[5]), melds)
    assert is_legal(post_draw(runs + " 4C", ROUNDS[5]), melds)
    relaxed = dataclasses.replace(ROUNDS[5], must_discard_to_go_out=False)
    after = apply_action(post_draw(runs, relaxed), melds, RNG)
    assert after.phase is Phase.ROUND_OVER and after.round_winner == 0
    assert after.round_scores is not None and after.round_scores[0] == 0


def test_last_card_can_be_laid_off_only_when_relaxed() -> None:
    run = DownPile(Rank.SIX, cards("6H 7H 8H 9H"), Suit.HEARTS, 6)
    lay = LayOff(cards("TH")[0], 0, 0)
    assert not is_legal(post_draw("TH", ROUNDS[1], (run,), down=True), lay)
    relaxed = dataclasses.replace(ROUNDS[1], must_discard_to_go_out=False)
    after = apply_action(post_draw("TH", relaxed, (run,), down=True), lay, RNG)
    assert after.round_winner == 0


def test_options_find_a_go_down_that_needs_a_wild_where_a_natural_is_contested() -> None:
    # The only 7 of hearts is needed by the set, so the joker must be the run's 7.
    hand = cards("7S 7C 7H 5H 6H 8H JK KD")
    found = {" ".join(map(str, a.melds[1])) for a in go_down_options(hand, ROUNDS[1])}
    assert "5H 6H JK 8H" in found


def _brute_force(hand: tuple[Card, ...], rules: RoundRules) -> bool:
    """Try every ordered pick for one set plus one run."""
    for i in range(len(hand)):
        for j in range(i + 1, len(hand)):
            for k in range(j + 1, len(hand)):
                three = (hand[i], hand[j], hand[k])
                rest = [c for n, c in enumerate(hand) if n not in (i, j, k)]
                naturals = {c.rank for c in three if not c.is_wild}
                if len(naturals) != 1:
                    continue
                if any(run_start(p, rules) is not None for p in permutations(rest, 4)):
                    return True
    return False


def test_options_are_legal_and_complete() -> None:
    rng, found = random.Random(1), 0
    # A dense corner of the deck, so that some hands can go down and some cannot.
    deck = [c for c in build_deck() if c.is_wild or 5 <= c.rank.value <= 9]
    for _ in range(60):
        hand = tuple(rng.sample(deck, 9))
        state = post_draw("KD", ROUNDS[1])
        state = dataclasses.replace(
            state, players=(PlayerState(hand, (), 0), *state.players[1:])
        )
        options = list(go_down_options(hand, ROUNDS[1]))
        assert all(is_legal(state, a) for a in options)
        assert bool(options) == _brute_force(hand, ROUNDS[1])
        found += bool(options)
    assert 0 < found < 60


@pytest.mark.parametrize("rules", ROUNDS[:4], ids=lambda r: f"round{r.number}")
def test_planner_finishes_rounds_and_no_card_is_lost(rules: RoundRules) -> None:
    rng = random.Random(rules.number)
    state = initial_state(rng, rules=rules)
    everything = sorted(map(str, build_deck()))
    for _ in range(3000):
        if state.phase is Phase.ROUND_OVER:
            break
        action = planner_action(state)
        assert is_legal(state, action)
        state = apply_action(state, action, rng)
    assert state.phase is Phase.ROUND_OVER and state.rules is rules
    seen = [*state.draw_pile, *state.discard_pile]
    for p in state.players:
        seen += [*p.hand, *(c for pile in p.down_piles for c in pile.cards)]
    assert sorted(map(str, seen)) == everything


def test_match_adds_up_and_rotates_the_deal() -> None:
    starters = []

    def spy(state: GameState, totals: tuple[int, ...]):  # type: ignore[no-untyped-def]
        if len(state.draw_pile) == 41 and state.phase is Phase.AWAITING_DRAW:
            starters.append((state.active_player, sum(totals)))
        return planner_policy(state, totals)

    result = play_match([spy] * 6, random.Random(4), rounds=ROUNDS[:3])
    assert [s for s, _ in dict.fromkeys(starters)][:1] == [0]
    assert {s for s, t in starters} >= {0, 1, 2}
    assert result.totals == tuple(sum(r[i] for r in result.rounds) for i in range(6))
    assert sum(result.shares) == pytest.approx(1.0)


def test_match_ties_are_split() -> None:
    assert MatchResult(((5, 5, 9, 9, 9, 9),)).shares == (0.5, 0.5, 0, 0, 0, 0)


def test_discard_still_ends_a_round() -> None:
    run = DownPile(Rank.SIX, cards("6H 7H 8H 9H"), Suit.HEARTS, 6)
    state = post_draw("KD", ROUNDS[1], (run,), down=True)
    assert apply_action(state, Discard(cards("KD")[0]), RNG).round_winner == 0
