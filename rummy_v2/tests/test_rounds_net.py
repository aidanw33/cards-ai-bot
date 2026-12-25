"""Tests for the six-round networks, their rewards and their play."""

from __future__ import annotations

import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rummy_v2.planner import planner_action
from rummy_v2.rounds.agent import net_move, play
from rummy_v2.rounds.layout import (
    ACT_DISCARD,
    ACT_RUN,
    ACT_SET,
    CARD_FEATURES,
    CARD_PART,
    EXTRA_SIZE,
    NUM_ACTIONS,
    NUM_CARDS,
    OBS_SIZE,
)
from rummy_v2.rounds.net import Actor, Critic, Outlook, run_progress, save_actor
from rummy_v2.rounds.table import RoundTable
from rummy_v2.rounds.train import OutlookTrainer
from rummy_v2.rounds.warmstart import record_round


def _random_actor() -> Actor:
    torch.manual_seed(0)
    actor = Actor(16, 2)
    for p in actor.parameters():
        torch.nn.init.normal_(p, std=0.2)
    return actor


def test_actor_is_a_distribution_over_legal_moves() -> None:
    table = RoundTable(random.Random(3), 2)
    mask = torch.from_numpy(table.mask())[None]
    lp = _random_actor()(torch.from_numpy(table.observe())[None], mask)
    assert lp.shape == (1, NUM_ACTIONS)
    assert lp.exp()[~mask].max() < 1e-6
    assert lp.exp().sum().item() == pytest.approx(1.0, abs=1e-5)


def test_actor_treats_suits_alike() -> None:
    """Swapping hearts and diamonds swaps the scores of their cards and runs."""
    actor = _random_actor()
    obs = torch.randint(0, 3, (1, OBS_SIZE), dtype=torch.int8)
    cards = obs[:, :CARD_PART].view(1, NUM_CARDS, CARD_FEATURES)
    order = [0, *range(1, 14), *range(27, 40), *range(14, 27), *range(40, 53)]
    swapped = torch.cat([cards[:, order].reshape(1, -1), obs[:, CARD_PART:]], 1)
    mask = torch.ones(1, NUM_ACTIONS, dtype=torch.bool)
    a, b = actor(obs, mask)[0], actor(swapped, mask)[0]
    torch.testing.assert_close(a[ACT_DISCARD : ACT_DISCARD + 53][order], b[ACT_DISCARD : ACT_DISCARD + 53], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(a[ACT_RUN + 11 : ACT_RUN + 22], b[ACT_RUN + 22 : ACT_RUN + 33], atol=1e-4, rtol=1e-4)


def test_critic_uses_hidden_hands() -> None:
    torch.manual_seed(0)
    critic = Critic(16, 1)
    obs = torch.zeros(1, OBS_SIZE, dtype=torch.int8)
    empty = torch.zeros(1, EXTRA_SIZE, dtype=torch.int8)
    assert critic(obs, empty).item() != critic(obs, empty + 2).item()


def test_outlook_is_exact_at_the_end_and_level_at_the_start() -> None:
    trainer = OutlookTrainer(1, 0)
    totals = np.array([[10, 10, 50, 60, 70, 80]] * 3, dtype=np.int32)
    out = trainer.value(totals, np.array([0, 3, 6]))
    assert out[0].tolist() == [0.5, 0.5, 0, 0, 0, 0]
    assert out[1].sum() == pytest.approx(1.0, abs=1e-5)
    assert out[2] == pytest.approx([1 / 6] * 6)


def test_outlook_does_not_care_about_seat_order() -> None:
    torch.manual_seed(1)
    net = Outlook()
    totals = torch.tensor([[10.0, 40, 50, 60, 70, 80]])
    left = torch.tensor([2])
    torch.testing.assert_close(net(totals, left).flip(1), net(totals.flip(1), left))


def test_outlook_learns_that_a_lead_helps() -> None:
    trainer = OutlookTrainer(1, 0)
    rng = np.random.default_rng(0)
    for _ in range(1500):
        early = 5 * rng.integers(0, 40, 6)
        trainer.record(0, early, 1)
        trainer.record(0, early + 5 * rng.integers(0, 20, 6), 0)
    trainer.fit(steps=60)
    chance = trainer.value(np.array([[0, 100, 100, 100, 100, 100]]), np.array([1]))[0]
    assert chance[0] > 0.6


def test_net_plays_whole_matches(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = str(tmp_path / "actor.pt")
    save_actor(Actor(16, 1), path)
    result = play([f"net:{path}"] * 6, seed=1)
    assert len(result.rounds) == 6 and sum(result.shares) == pytest.approx(1.0)


def test_net_makes_waiting_lay_offs_first() -> None:
    """The deck draw can happen inside another player's pass."""
    actor, waiting = Actor(16, 1), 0
    for seed in range(15):
        table = RoundTable(random.Random(seed), 1)
        for _ in range(1500):
            if table.over:
                break
            if table.seat != 0 or table.next_lay_off() is None:
                table.apply(planner_action(table.state))
                continue
            waiting += 1
            net_move(actor, table)
            if not table.over and table.seat == 0:
                assert table.next_lay_off() is None
    assert waiting


def test_warm_start_labels_are_legal_and_reach_a_go_down() -> None:
    laid = 0
    for r in (1, 3):
        got = record_round(seed=r, round_index=r, slip=0.05)
        assert got is not None
        assert got["mask"][np.arange(len(got["act"])), got["act"]].all()
        laid += int((got["act"] >= ACT_SET).sum())
    assert laid


def test_run_progress_counts_the_best_run_through_a_card() -> None:
    held = torch.zeros(1, 4, 13)
    held[0, 0, [3, 4, 6]] = 1  # five, six, eight of spades
    held[0, 1, [0, 1, 12]] = 1  # two, three, ace of hearts
    best = run_progress(held)[0]
    assert best[0].tolist() == [1, 2, 2, 3, 3, 3, 3, 2, 1, 1, 0, 0, 0]
    assert best[1, 12] == 3 and best[1, 2] == 3 and best[1, 5] == 0 and best[2].sum() == 0


def test_draw_choice_depends_on_the_card_on_offer() -> None:
    actor = _random_actor()
    obs = torch.zeros(2, OBS_SIZE, dtype=torch.int8)
    obs[0, 10 * CARD_FEATURES + 2] = 1
    obs[1, 30 * CARD_FEATURES + 2] = 1
    lp = actor(obs, torch.ones(2, NUM_ACTIONS, dtype=torch.bool))
    assert (lp[0, :4] - lp[1, :4]).abs().max() > 1e-3
