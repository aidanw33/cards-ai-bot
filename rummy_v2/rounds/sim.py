"""ctypes wrapper around the six-round `sim.cpp`. Only training needs it."""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np

from rummy_v2.fast.sim import compile_library
from rummy_v2.rounds.layout import (
    CARD_FEATURES,
    EXTRA_SIZE,
    GLOBAL_FEATURES,
    NUM_ACTIONS,
    OBS_SIZE,
)
from rummy_v2.state import NUM_PLAYERS, ROUNDS, RoundRules


@lru_cache(maxsize=1)
def _load() -> ctypes.CDLL:
    lib = compile_library(Path(__file__).with_name("sim.cpp"))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    lib.rounds_new.restype = ptr
    lib.rounds_new.argtypes = [
        integer, ctypes.c_uint64, ptr, integer, integer, integer, integer,
    ]
    lib.rounds_free.argtypes = [ptr]
    lib.rounds_load.argtypes = [ptr, integer, integer, ptr, ptr]
    lib.rounds_observe.argtypes = [ptr] * 5
    lib.rounds_step.argtypes = [ptr] * 6 + [integer]
    lib.rounds_step.restype = integer
    sizes = np.zeros(5, dtype=np.int32)
    lib.rounds_sizes(ptr(sizes.ctypes.data))
    expected = [CARD_FEATURES, GLOBAL_FEATURES, OBS_SIZE, EXTRA_SIZE, NUM_ACTIONS]
    if sizes.tolist() != expected:
        raise RuntimeError(f"layout.py {expected} != sim.cpp {sizes.tolist()}")
    return lib


class MatchSim:
    """`n` independent six-round matches. After `observe`: `obs`, `extra`,
    `mask`, `seat`. After `step`, where `done`: `round`, `score`, `total`."""

    def __init__(
        self,
        n: int,
        seed: int = 0,
        *,
        rules: Sequence[RoundRules] = ROUNDS,
        skip_forced: bool = True,
        no_shuffle: bool = False,
        max_steps: int = 1500,
        stagger: bool = False,
    ) -> None:
        if len(rules) != len(ROUNDS):
            raise ValueError("need rules for all six rounds")
        packed = np.array(
            [
                [
                    r.sets, r.runs, r.hand_size, r.max_buys,
                    r.ace_low, r.ace_high, r.must_discard_to_go_out,
                ]
                for r in rules
            ],
            dtype=np.int32,
        )
        self._lib = _load()
        self.n = n
        self._handle = self._lib.rounds_new(
            n, seed, packed.ctypes.data, skip_forced, no_shuffle, max_steps, stagger
        )
        self.obs = np.zeros((n, OBS_SIZE), dtype=np.int8)
        self.extra = np.zeros((n, EXTRA_SIZE), dtype=np.int8)
        self.mask = np.zeros((n, NUM_ACTIONS), dtype=np.bool_)
        self.seat = np.zeros(n, dtype=np.int32)
        self.done = np.zeros(n, dtype=np.uint8)
        self.round = np.zeros(n, dtype=np.int32)
        self.score = np.zeros((n, NUM_PLAYERS), dtype=np.int32)
        self.total = np.zeros((n, NUM_PLAYERS), dtype=np.int32)

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle is not None:
            self._lib.rounds_free(handle)
            self._handle = None

    def load(self, i: int, round_index: int, totals: Sequence[int], deck: Sequence[int]) -> None:
        """Restart game `i` in a given round from an explicit deal order."""
        cards = np.asarray(deck, dtype=np.uint8)
        points = np.asarray(totals, dtype=np.int32)
        if cards.shape != (108,) or points.shape != (NUM_PLAYERS,):
            raise ValueError("need 108 cards and one total per seat")
        self._lib.rounds_load(
            self._handle, i, round_index, points.ctypes.data, cards.ctypes.data
        )

    def observe(self) -> None:
        self._lib.rounds_observe(
            self._handle,
            self.obs.ctypes.data,
            self.extra.ctypes.data,
            self.mask.ctypes.data,
            self.seat.ctypes.data,
        )

    def step(self, actions: np.ndarray, proceed: bool = True) -> None:
        arr = np.ascontiguousarray(actions, dtype=np.int32)
        if arr.shape != (self.n,):
            raise ValueError(f"expected {self.n} actions, got shape {arr.shape}")
        bad = self._lib.rounds_step(
            self._handle,
            arr.ctypes.data,
            self.done.ctypes.data,
            self.round.ctypes.data,
            self.score.ctypes.data,
            self.total.ctypes.data,
            proceed,
        )
        if bad:
            raise ValueError(f"{bad} illegal actions")
