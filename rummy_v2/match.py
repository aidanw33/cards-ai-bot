"""Full six-round games: lowest total after round 6 wins (RULES.md §10)."""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from rummy_v2.actions import Action
from rummy_v2.engine import apply_action
from rummy_v2.planner import planner_action
from rummy_v2.state import NUM_PLAYERS, ROUNDS, GameState, Phase, RoundRules, initial_state

# (state, points before this round by seat) -> action for whoever must act.
MatchPolicy = Callable[[GameState, tuple[int, ...]], Action]
MAX_ACTIONS = 5000


@dataclass(frozen=True, slots=True)
class MatchResult:
    rounds: tuple[tuple[int, ...], ...]  # points by round, then seat

    @property
    def totals(self) -> tuple[int, ...]:
        return tuple(sum(col) for col in zip(*self.rounds))

    @property
    def shares(self) -> tuple[float, ...]:
        """1 for the winner, split evenly on a tie."""
        low = min(self.totals)
        winners = self.totals.count(low)
        return tuple((t == low) / winners for t in self.totals)


def play_match(
    policies: Sequence[MatchPolicy],
    rng: random.Random,
    rounds: Sequence[RoundRules] = ROUNDS,
    dealer: int = NUM_PLAYERS - 1,
) -> MatchResult:
    """`policies[i]` plays seat i throughout; the deal moves one seat a round.

    A round nobody finishes within MAX_ACTIONS ends there, and everyone scores
    the cards they hold.
    """
    if len(policies) != NUM_PLAYERS:
        raise ValueError(f"need {NUM_PLAYERS} policies, got {len(policies)}")
    totals = (0,) * NUM_PLAYERS
    played = []
    for i, rules in enumerate(rounds):
        state = initial_state(rng, dealer=(dealer + i) % NUM_PLAYERS, rules=rules)
        for _ in range(MAX_ACTIONS):
            if state.phase is Phase.ROUND_OVER:
                break
            seat = (
                state.buy_offer_to
                if state.phase is Phase.BUY_CASCADE
                else state.active_player
            )
            state = apply_action(state, policies[seat](state, totals), rng)
        scores = tuple(sum(c.point_value for c in p.hand) for p in state.players)
        played.append(scores)
        totals = tuple(a + b for a, b in zip(totals, scores))
    return MatchResult(tuple(played))


def planner_policy(state: GameState, totals: tuple[int, ...]) -> Action:
    return planner_action(state)
