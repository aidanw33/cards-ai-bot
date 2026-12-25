"""Tests for the self-play network, its training maths and its play."""

from __future__ import annotations

import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rummy_v2.arena import play_game
from rummy_v2.expert import expert_action, view
from rummy_v2.fast.agent import net_move
from rummy_v2.fast.layout import (
    ACT_DISCARD,
    ACT_MELD,
    EXTRA_SIZE,
    NUM_ACTIONS,
    NUM_BUCKETS,
    OBS_SIZE,
    RANK_FEATURES,
)
from rummy_v2.fast.net import Actor, Critic, load_actor, save_actor
from rummy_v2.fast.selfplay import advantages, margins
from rummy_v2.fast.table import Table


def test_actor_never_picks_illegal_moves() -> None:
    table = Table(random.Random(3))
    actor = Actor(16, 1)
    mask = torch.from_numpy(table.mask())[None]
    lp = actor(torch.from_numpy(table.observe())[None], mask)
    assert lp.shape == (1, NUM_ACTIONS)
    assert lp.exp()[~mask].max() < 1e-6
    assert lp.exp().sum().item() == pytest.approx(1.0, abs=1e-5)


def test_actor_treats_ranks_alike() -> None:
    """Swapping two ranks in the observation swaps their scores."""
    torch.manual_seed(0)
    actor = Actor(16, 2)
    for p in actor.parameters():
        torch.nn.init.normal_(p, std=0.3)
    obs = torch.randint(0, 4, (1, OBS_SIZE), dtype=torch.int8)
    order = list(range(NUM_BUCKETS))
    order[4], order[9] = 9, 4
    split = NUM_BUCKETS * RANK_FEATURES
    ranks = obs[:, :split].view(1, NUM_BUCKETS, RANK_FEATURES)
    swapped = torch.cat([ranks[:, order].reshape(1, -1), obs[:, split:]], 1)
    mask = torch.ones(1, NUM_ACTIONS, dtype=torch.bool)
    a, b = actor(obs, mask)[0], actor(swapped, mask)[0]
    assert a[ACT_DISCARD + 4].item() == pytest.approx(b[ACT_DISCARD + 9].item(), abs=1e-4)
    assert a[ACT_MELD + 3 * 3 + 1].item() == pytest.approx(
        b[ACT_MELD + 8 * 3 + 1].item(), abs=1e-4
    )
    assert a[0].item() == pytest.approx(b[0].item(), abs=1e-4)


def test_critic_uses_hidden_hands() -> None:
    torch.manual_seed(0)
    critic = Critic(16, 1)
    obs = torch.zeros(1, OBS_SIZE, dtype=torch.int8)
    empty = torch.zeros(1, EXTRA_SIZE, dtype=torch.int8)
    assert critic(obs, empty).item() != critic(obs, empty + 2).item()


def test_margins_sum_to_zero_and_reward_low_scores() -> None:
    m = margins(np.array([[0, 30, 30, 30, 30, 30]]))
    assert m[0, 0] == pytest.approx(1.0)
    assert m.sum() == pytest.approx(0.0)


def test_advantages_follow_each_seat() -> None:
    # Seats 0, 1, 0 act, the round ends, then seat 1 acts in a new round.
    seat = np.array([[0], [1], [0], [1]])
    value = np.array([[0.5], [0.2], [0.7], [0.9]], dtype=np.float32)
    done = np.array([[0], [0], [1], [0]], dtype=np.uint8)
    reward = np.zeros((4, 1, 6), dtype=np.float32)
    reward[2, 0, :2] = [1.0, -1.0]
    adv, ok = advantages(seat, value, done, reward, lam=0.5)
    assert ok[:, 0].tolist() == [True, True, True, False]
    assert adv[2, 0] == pytest.approx(0.3)  # 1.0 - 0.7
    assert adv[1, 0] == pytest.approx(-1.2)  # paid although seat 0 ended it
    assert adv[0, 0] == pytest.approx(0.2 + 0.5 * 0.3)


def test_saved_actor_plays_a_full_game(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = str(tmp_path / "actor.pt")
    actor = Actor(16, 1)
    save_actor(actor, path)
    again = load_actor(path)
    for a, b in zip(actor.parameters(), again.parameters()):
        assert torch.equal(a, b)
    ends = [play_game([f"net:{path}"] + ["structured"] * 5, s, s % 6) for s in range(4)]
    assert any(e is not None and e.is_round_over for e in ends)


def test_net_lays_off_after_a_draw_triggered_by_another_player(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Regression: the deck draw happens inside an opponent's PassBuy."""
    actor, laid = Actor(16, 1), 0
    for seed in range(12):
        table = Table(random.Random(seed))
        for _ in range(3000):
            if table.over:
                break
            if table.seat != 0:
                table.apply(expert_action(view(table.state)))
                continue
            waiting = table.next_lay_off() is not None
            laid += waiting
            net_move(actor, table)
            if waiting and table.seat == 0 and not table.over:
                assert table.next_lay_off() is None
    assert laid > 0
