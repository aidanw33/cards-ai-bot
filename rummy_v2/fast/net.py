"""Networks for the self-play agent.

In round 1 the ranks are interchangeable apart from their points and number of
copies. `RankNet` uses that: one shared block reads every rank, ranks exchange
information through pooling, and the same head scores "discard this rank" for
every rank. What it learns about nines carries over to queens for free, which
the older flat MLP (`rummy_v2.policy.PolicyNet`) had to learn 13 times.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rummy_v2.fast.layout import (
    ACT_DISCARD,
    ACT_MELD,
    EXTRA_PER_RANK,
    GLOBAL_FEATURES,
    GLOBAL_SCALE,
    NUM_ACTIONS,
    NUM_BUCKETS,
    RANK_FEATURES,
    RANK_SCALE,
)

_RANK_PART = NUM_BUCKETS * RANK_FEATURES


class _Block(nn.Module):
    """Update each rank from itself and a summary of all ranks."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.own = nn.Linear(width, width)
        self.pooled = nn.Linear(2 * width, width)
        self.out = nn.Linear(width, width)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = self.norm(h)
        summary = torch.cat([x.mean(1), x.amax(1)], -1)
        y = torch.relu(self.own(x) + self.pooled(summary).unsqueeze(1))
        updated: torch.Tensor = h + self.out(y)
        return updated


class RankNet(nn.Module):
    """Trunk shared by the actor and the critic designs (separate instances).

    `extra` features per rank let the critic see opponents' real hands during
    training. The actor never gets them.
    """

    rank_scale: torch.Tensor
    global_scale: torch.Tensor

    def __init__(self, width: int, blocks: int, extra: int = 0) -> None:
        super().__init__()
        self.extra = extra
        self.rank_in = nn.Linear(RANK_FEATURES + extra, width)
        self.global_in = nn.Linear(GLOBAL_FEATURES, width)
        self.blocks = nn.ModuleList(_Block(width) for _ in range(blocks))
        self.norm = nn.LayerNorm(width)
        self.register_buffer("rank_scale", torch.tensor(RANK_SCALE), persistent=False)
        self.register_buffer("global_scale", torch.tensor(GLOBAL_SCALE), persistent=False)

    def forward(self, obs: torch.Tensor, extra: torch.Tensor | None = None) -> torch.Tensor:
        ranks = obs[:, :_RANK_PART].float().view(-1, NUM_BUCKETS, RANK_FEATURES)
        ranks = ranks / self.rank_scale
        if self.extra:
            assert extra is not None
            hands = extra.float().view(-1, NUM_BUCKETS, self.extra) / 3.0
            ranks = torch.cat([ranks, hands], -1)
        table = obs[:, _RANK_PART:].float() / self.global_scale
        h = torch.relu(self.rank_in(ranks) + self.global_in(table).unsqueeze(1))
        for block in self.blocks:
            h = block(h)
        normed: torch.Tensor = self.norm(h)
        return normed


class Actor(nn.Module):
    def __init__(self, width: int = 64, blocks: int = 2) -> None:
        super().__init__()
        self.config = {"width": width, "blocks": blocks}
        self.trunk = RankNet(width, blocks)
        self.rank_head = nn.Linear(width, 4)  # discard; set using 0, 1, 2 wilds
        self.table_head = nn.Linear(2 * width, ACT_DISCARD)  # deck, take, buy, pass
        for head in (self.rank_head, self.table_head):
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Log-probabilities of every action; illegal ones are ~ -inf."""
        h = self.trunk(obs)
        per_rank = self.rank_head(h)
        table = self.table_head(torch.cat([h.mean(1), h.amax(1)], -1))
        logits = torch.cat(
            [table, per_rank[:, :, 0], per_rank[:, 1:, 1:].flatten(1)], -1
        ).float()
        return torch.log_softmax(logits.masked_fill(~mask, -1e9), -1)


class Critic(nn.Module):
    """Predicts the final margin, seeing all hands. Training only."""

    def __init__(self, width: int = 64, blocks: int = 2) -> None:
        super().__init__()
        self.trunk = RankNet(width, blocks, extra=EXTRA_PER_RANK)
        self.head = nn.Sequential(
            nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, 1)
        )

    def forward(self, obs: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
        h = self.trunk(obs, extra)
        value: torch.Tensor = self.head(torch.cat([h.mean(1), h.amax(1)], -1))
        return value.float().squeeze(-1)


assert ACT_MELD + (NUM_BUCKETS - 1) * 3 == NUM_ACTIONS


def save_actor(actor: Actor, path: str) -> None:
    torch.save({"config": actor.config, "state": actor.state_dict()}, path)


def load_actor(path: str) -> Actor:
    data = torch.load(path, map_location="cpu", weights_only=True)
    actor = Actor(**data["config"])
    actor.load_state_dict(data["state"])
    return actor.eval()
