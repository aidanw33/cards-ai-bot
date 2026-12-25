"""The six-round simulator must agree with the engine move for move."""

from __future__ import annotations

import dataclasses
import random
import shutil

import numpy as np
import pytest

from rummy_v2.rounds.layout import ACT_BUY, ACT_DECK, ACT_DISCARD, ACT_SET, card_id
from rummy_v2.rounds.sim import MatchSim
from rummy_v2.rounds.table import RoundTable
from rummy_v2.state import NUM_PLAYERS, ROUNDS, RoundRules, initial_state

pytestmark = pytest.mark.skipif(shutil.which("c++") is None, reason="needs a C++ compiler")

RELAXED = tuple(
    dataclasses.replace(
        r, hand_size=11 + (r.number > 3), max_buys=2, ace_low=False, must_discard_to_go_out=False
    )
    for r in ROUNDS
)


class _NoShuffle(random.Random):
    """Makes mid-game reshuffles deterministic so both engines agree."""

    def shuffle(self, x) -> None:  # type: ignore[no-untyped-def, override]
        return None


@pytest.mark.parametrize("rules", [ROUNDS, RELAXED], ids=["standard", "relaxed"])
@pytest.mark.parametrize("index", range(6))
def test_replay_matches_engine(index: int, rules: tuple[RoundRules, ...]) -> None:
    rng = random.Random(index)
    finished = downs = 0
    for seed in range(6):
        state = initial_state(
            random.Random(seed), dealer=(index - 1) % NUM_PLAYERS, rules=rules[index]
        )
        # The simulator deals by seat number, whoever starts.
        order = [c for p in state.players for c in p.hand]
        order += [*state.discard_pile, *state.draw_pile]
        totals = [5 * rng.randrange(60) for _ in range(NUM_PLAYERS)]
        table = RoundTable(_NoShuffle(), index, totals, rules, state)
        sim = MatchSim(1, rules=rules, skip_forced=False, no_shuffle=True, max_steps=10**6)
        sim.load(0, index, totals, [card_id(c) for c in order])
        for _ in range(500):
            sim.observe()
            assert sim.seat[0] == table.seat
            np.testing.assert_array_equal(sim.mask[0], table.mask())
            np.testing.assert_array_equal(sim.obs[0], table.observe())
            np.testing.assert_array_equal(sim.extra[0], table.hidden_hands())
            legal = np.flatnonzero(sim.mask[0])
            act = int(rng.choice(legal))
            if sim.mask[0][ACT_BUY]:  # buy often: more cards, more melds
                act = ACT_BUY if rng.random() < 0.6 else ACT_BUY + 1
            if legal[-1] >= ACT_SET and rng.random() < 0.8:
                act = int(rng.choice(legal[legal >= ACT_SET]))
                downs += 1
            elif sim.mask[0][ACT_DISCARD] and act == ACT_DISCARD:
                act = int(legal[-1])  # hold on to wilds
            table.play(act)
            sim.step(np.array([act]), proceed=False)
            assert bool(sim.done[0]) == table.over
            if table.over:
                assert table.state.round_scores is not None
                assert tuple(sim.score[0]) == table.state.round_scores
                expected = [a + b for a, b in zip(totals, table.state.round_scores)]
                assert sim.total[0].tolist() == expected
                finished += 1
                break
    assert finished and downs


def test_matches_run_through_all_rounds_and_reset() -> None:
    sim = MatchSim(64, seed=3)
    rng = np.random.default_rng(0)
    seen: list[int] = []
    running = np.zeros((64, NUM_PLAYERS), dtype=np.int64)
    for _ in range(4000):
        sim.observe()
        weight = sim.mask * rng.random(sim.mask.shape)
        weight[:, ACT_SET:] *= 20
        sim.step(weight.argmax(1))
        for i in np.flatnonzero(sim.done):
            running[i] += sim.score[i]
            assert (running[i] == sim.total[i]).all()
            if i == 0:
                seen.append(int(sim.round[0]))
            if sim.round[i] == 5:
                running[i] = 0
        if len(seen) >= 8:
            break
    assert seen[:8] == [0, 1, 2, 3, 4, 5, 0, 1]


def test_illegal_action_is_rejected() -> None:
    sim = MatchSim(1)
    with pytest.raises(ValueError, match="illegal"):
        sim.step(np.array([ACT_SET]))
    sim.step(np.array([ACT_DECK]))
