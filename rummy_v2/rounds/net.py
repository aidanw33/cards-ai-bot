"""Networks for six-round self-play.

Sets are about ranks and runs are about suits, so the trunk keeps one vector per
rank (plus one for wilds) and one per suit. The four suits share weights, so a
lesson learned in hearts holds in spades. Ranks share weights too, but each has
its own embedding, because runs and points make a five different from a king.

Every block builds a small grid over the 52 (suit, rank) cells from both sides
and feeds it back, which is how "the seven I need for this set is also the
seven in that run" can be seen. Whether to take or buy depends almost entirely on
one card, so that decision also gets the vectors of the card on offer; without
them a network copying the planner passed on 80% of the cards it would buy.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rummy_v2.rounds.layout import (
    ACT_DISCARD,
    CARD_FEATURES,
    CARD_PART,
    CARD_SCALE,
    EXTRA_PER_CARD,
    GLOBAL_FEATURES,
    GLOBAL_SCALE,
    NUM_CARDS,
    RANK_PART,
)
from rummy_v2.state import RUN_SIZE

RANKS, SUITS = 13, 4
GRID = 12  # channels per card cell
TOP = 2  # the card feature that marks the top of the discard pile


def run_progress(held: torch.Tensor) -> torch.Tensor:
    """For each (suit, rank) cell, the most cards held in any four-card run
    through it. `held` is [n, 4, 13] zeros and ones; aces count at both ends."""
    line = torch.cat([held[..., -1:], held], -1)  # positions 1 (ace) to 14 (ace)
    runs = line.unfold(-1, RUN_SIZE, 1).sum(-1)
    edge = RUN_SIZE - 1
    best = nn.functional.pad(runs, (edge, edge)).unfold(-1, RUN_SIZE, 1).amax(-1)
    ace = torch.maximum(best[..., :1], best[..., -1:])
    return torch.cat([best[..., 1:-1], ace], -1)


def _mlp(inputs: int, width: int) -> nn.Sequential:
    out = nn.Linear(width, width)
    nn.init.zeros_(out.weight)
    nn.init.zeros_(out.bias)
    return nn.Sequential(nn.Linear(inputs, width), nn.ReLU(), out)


class _Block(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.rank_norm = nn.LayerNorm(width)
        self.suit_norm = nn.LayerNorm(width)
        self.rank_to_grid = nn.Linear(width, GRID)
        self.suit_to_grid = nn.Linear(width, RANKS * GRID)
        self.rank_mlp = _mlp(2 * width + 2 * GRID, width)
        self.suit_mlp = _mlp(2 * width + RANKS * GRID, width)

    def forward(
        self, ranks: torch.Tensor, suits: torch.Tensor, cells: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = ranks.shape[0]
        r, s = self.rank_norm(ranks), self.suit_norm(suits)
        grid = self.rank_to_grid(r[:, 1:])[:, None] + self.suit_to_grid(s).view(
            n, SUITS, RANKS, GRID
        )
        grid = torch.relu(grid + cells)
        by_rank = torch.cat([grid.sum(1), grid.amax(1)], -1)
        by_rank = torch.cat([by_rank.new_zeros(n, 1, 2 * GRID), by_rank], 1)
        everyone = (r.mean(1) + s.mean(1))[:, None]
        ranks = ranks + self.rank_mlp(
            torch.cat([r, everyone.expand_as(r), by_rank], -1)
        )
        suits = suits + self.suit_mlp(
            torch.cat([s, everyone.expand_as(s), grid.flatten(2)], -1)
        )
        return ranks, suits


class Trunk(nn.Module):
    card_scale: torch.Tensor
    global_scale: torch.Tensor

    def __init__(self, width: int, blocks: int, extra: int = 0) -> None:
        super().__init__()
        self.extra = extra
        features = CARD_FEATURES + 3 + extra  # + "own at least one / two", run progress
        self.cell_in = nn.Linear(features, GRID)
        self.rank_in = nn.Linear(features + 1, width)
        self.suit_in = nn.Linear(features * RANKS, width)
        self.global_in = nn.Linear(GLOBAL_FEATURES, width)
        self.rank_embedding = nn.Parameter(torch.randn(1 + RANKS, width) * 0.5)
        self.blocks = nn.ModuleList(_Block(width) for _ in range(blocks))
        self.rank_norm = nn.LayerNorm(width)
        self.suit_norm = nn.LayerNorm(width)
        self.register_buffer("card_scale", torch.tensor(CARD_SCALE), persistent=False)
        self.register_buffer("global_scale", torch.tensor(GLOBAL_SCALE), persistent=False)

    def forward(
        self, obs: torch.Tensor, extra: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Rank vectors [n, 14, w] (wilds first), suit vectors [n, 4, w] and
        card cells [n, 4, 13, GRID]."""
        n = obs.shape[0]
        cards = obs[:, :CARD_PART].float().view(n, NUM_CARDS, CARD_FEATURES)
        own = cards[:, :, :1]
        held = (own >= 1).float()
        progress = run_progress(held[:, 1:, 0].view(n, SUITS, RANKS)).view(n, -1, 1)
        progress = torch.cat([progress.new_zeros(n, 1, 1), progress], 1) / RUN_SIZE
        parts = [cards / self.card_scale, held, (own >= 2).float(), progress]
        if self.extra:
            assert extra is not None
            parts.append(extra.float().view(n, NUM_CARDS, self.extra))
        cards = torch.cat(parts, -1)
        naturals = cards[:, 1:].view(n, SUITS, RANKS, -1)
        table = self.global_in(obs[:, CARD_PART + RANK_PART :].float() / self.global_scale)
        is_open = obs[:, CARD_PART : CARD_PART + RANK_PART].float()

        by_rank = torch.cat([naturals.sum(1), is_open[:, :, None]], -1)
        wild = torch.cat([cards[:, :1], cards.new_zeros(n, 1, 1)], -1)
        ranks = torch.relu(
            self.rank_in(torch.cat([wild, by_rank], 1)) + self.rank_embedding + table[:, None]
        )
        suits = torch.relu(self.suit_in(naturals.flatten(2)) + table[:, None])
        cells = self.cell_in(naturals)
        for block in self.blocks:
            ranks, suits = block(ranks, suits, cells)
        return self.rank_norm(ranks), self.suit_norm(suits), cells


def _summary(
    obs: torch.Tensor, ranks: torch.Tensor, suits: torch.Tensor, cells: torch.Tensor
) -> torch.Tensor:
    """The whole table, plus the card on offer (all zeros if there is none)."""
    n = obs.shape[0]
    top = obs[:, TOP:CARD_PART:CARD_FEATURES].to(ranks.dtype)
    at = top[:, 1:].reshape(n, SUITS, RANKS)
    top_rank = torch.cat([top[:, :1], at.sum(1)], 1)
    return torch.cat(
        [
            ranks.mean(1),
            ranks.amax(1),
            suits.mean(1),
            suits.amax(1),
            (ranks * top_rank[:, :, None]).sum(1),
            (suits * at.sum(2)[:, :, None]).sum(1),
            (cells * at[..., None]).sum((1, 2)),
        ],
        -1,
    )


def _summary_size(width: int) -> int:
    return 6 * width + GRID


class Actor(nn.Module):
    def __init__(self, width: int = 96, blocks: int = 2) -> None:
        super().__init__()
        self.config = {"width": width, "blocks": blocks}
        self.trunk = Trunk(width, blocks)
        self.table_head = nn.Sequential(
            nn.Linear(_summary_size(width), width), nn.ReLU(), nn.Linear(width, ACT_DISCARD)
        )
        self.rank_head = nn.Linear(width, 1 + 3)  # discard this rank; set with 0-2 wilds
        self.rank_key = nn.Linear(width, GRID)
        self.suit_key = nn.Linear(width, RANKS * GRID)
        self.cell_head = nn.Linear(GRID, 1)
        self.run_head = nn.Linear(width, 11)
        for head in (self.table_head[-1], self.rank_head, self.cell_head, self.run_head):
            assert isinstance(head, nn.Linear)
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Log-probabilities of every action; illegal ones are ~ -inf."""
        n = obs.shape[0]
        ranks, suits, cells = self.trunk(obs)
        by_rank = self.rank_head(ranks)
        grid = torch.relu(
            self.rank_key(ranks[:, 1:])[:, None]
            + self.suit_key(suits).view(n, SUITS, RANKS, GRID)
            + cells
        )
        discard = by_rank[:, None, 1:, 0] + self.cell_head(grid).squeeze(-1)
        logits = torch.cat(
            [
                self.table_head(_summary(obs, ranks, suits, cells)),
                by_rank[:, :1, 0],
                discard.flatten(1),
                by_rank[:, 1:, 1:].flatten(1),
                self.run_head(suits).flatten(1),
            ],
            -1,
        ).float()
        return torch.log_softmax(logits.masked_fill(~mask, -1e9), -1)


class Critic(nn.Module):
    """Predicts the reward still to come, seeing all hands. Training only."""

    def __init__(self, width: int = 96, blocks: int = 2) -> None:
        super().__init__()
        self.trunk = Trunk(width, blocks, extra=EXTRA_PER_CARD)
        self.head = nn.Sequential(
            nn.Linear(_summary_size(width), width), nn.ReLU(), nn.Linear(width, 1)
        )

    def forward(self, obs: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
        ranks, suits, cells = self.trunk(obs, extra)
        value: torch.Tensor = self.head(_summary(obs, ranks, suits, cells))
        return value.float().squeeze(-1)


class Outlook(nn.Module):
    """Chance that each seat wins the match, from the totals between rounds.

    `rounds_left` is 0 to 5. With none left the answer is exact: the lowest
    total wins, and ties split the win.
    """

    def __init__(self, width: int = 64) -> None:
        super().__init__()
        self.seat = nn.Sequential(nn.Linear(8, width), nn.ReLU(), nn.Linear(width, width))
        self.out = nn.Sequential(
            nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, 1)
        )

    def logits(self, totals: torch.Tensor, rounds_left: torch.Tensor) -> torch.Tensor:
        gap = (totals - totals.mean(1, keepdim=True)) / 50.0
        behind = (totals - totals.amin(1, keepdim=True)) / 50.0
        left = nn.functional.one_hot(rounds_left.long(), 6).float()
        x = torch.cat(
            [gap[:, :, None], behind[:, :, None], left[:, None].expand(-1, 6, -1)], -1
        )
        h = self.seat(x)
        pooled = h.mean(1, keepdim=True).expand_as(h)
        logit: torch.Tensor = self.out(torch.cat([h, pooled], -1)).squeeze(-1)
        return logit

    def forward(self, totals: torch.Tensor, rounds_left: torch.Tensor) -> torch.Tensor:
        totals = totals.float()
        learned = self.logits(totals, rounds_left).softmax(-1)
        winners = (totals == totals.amin(1, keepdim=True)).float()
        exact = winners / winners.sum(1, keepdim=True)
        return torch.where(rounds_left[:, None] == 0, exact, learned)


def save_actor(actor: Actor, path: str) -> None:
    torch.save({"config": actor.config, "state": actor.state_dict()}, path)


def load_actor(path: str) -> Actor:
    data = torch.load(path, map_location="cpu", weights_only=True)
    actor = Actor(**data["config"])
    actor.load_state_dict(data["state"])
    return actor.eval()
