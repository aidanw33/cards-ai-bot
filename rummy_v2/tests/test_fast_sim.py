"""The C++ simulator must agree with the reference engine move for move."""

from __future__ import annotations

import random
import shutil

import numpy as np
import pytest

from rummy_v2.cards import build_deck
from rummy_v2.env import card_to_rank_idx
from rummy_v2.fast.layout import ACT_BUY, ACT_MELD, NUM_MELDS
from rummy_v2.fast.sim import BatchSim
from rummy_v2.fast.table import Table
from rummy_v2.state import HAND_SIZE, NUM_PLAYERS, initial_state

pytestmark = pytest.mark.skipif(shutil.which("c++") is None, reason="needs a C++ compiler")


class _NoShuffle(random.Random):
    """Makes mid-game reshuffles deterministic so both engines agree."""

    def shuffle(self, x) -> None:  # type: ignore[no-untyped-def, override]
        return None


def _deal_order(seed: int):
    state = initial_state(random.Random(seed))
    cards = [c for p in state.players for c in p.hand]
    cards += list(state.discard_pile) + list(state.draw_pile)
    return state, [card_to_rank_idx(c) for c in cards]


@pytest.mark.parametrize("buy_bias", [0.05, 0.9])
def test_replay_matches_engine(buy_bias: float) -> None:
    rng = random.Random(7)
    reshuffles = finished = melds = 0
    for seed in range(60):
        state, deck = _deal_order(seed)
        table = Table(_NoShuffle(), state)
        sim = BatchSim(1, skip_forced=False, no_shuffle=True, max_steps=100_000)
        sim.load_deck(0, deck)
        for _ in range(3000):
            sim.observe()
            assert sim.seat[0] == table.seat
            np.testing.assert_array_equal(sim.mask[0], table.mask())
            np.testing.assert_array_equal(sim.obs[0], table.observe())
            np.testing.assert_array_equal(sim.extra[0], table.hidden_hands())
            legal = np.flatnonzero(sim.mask[0])
            act = int(rng.choice(legal))
            if sim.mask[0][ACT_BUY]:
                act = ACT_BUY if rng.random() < buy_bias else ACT_BUY + 1
            if (meld := legal[legal >= ACT_MELD]).size and rng.random() < 0.5:
                act = int(rng.choice(meld))
                melds += 1
            before = len(table.state.draw_pile)
            table.play(act)
            sim.step(np.array([act]), redeal=False)
            reshuffles += len(table.state.draw_pile) > before
            assert bool(sim.done[0]) == table.over
            if table.over:
                assert tuple(sim.score[0]) == table.state.round_scores
                finished += 1
                break
    # Coverage check: random heavy buyers often never finish, which is fine.
    assert finished >= 20 and reshuffles > 10 and melds > 50


def test_random_deals_are_valid_and_seeded() -> None:
    a, b, c = BatchSim(64, seed=1), BatchSim(64, seed=1), BatchSim(64, seed=2)
    for s in (a, b, c):
        s.observe()
    np.testing.assert_array_equal(a.obs, b.obs)
    assert (a.obs != c.obs).any()
    hands = a.obs[:, : 14 * 20].reshape(64, 14, 20)[:, :, 0].sum(1)
    assert (hands == HAND_SIZE).all()
    everyone = hands + a.extra.sum(1)
    assert (everyone == HAND_SIZE * NUM_PLAYERS).all()
    assert len(build_deck()) == 108


def test_illegal_action_is_rejected() -> None:
    sim = BatchSim(2)
    with pytest.raises(ValueError, match="illegal"):
        sim.step(np.array([ACT_MELD + NUM_MELDS - 1, 0]))
