"""ctypes wrapper around `sim.cpp`, compiled on first use with the local C++
compiler. Only training needs it; playing with a trained model does not."""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from rummy_v2.fast.layout import (
    EXTRA_SIZE,
    GLOBAL_FEATURES,
    NUM_ACTIONS,
    OBS_SIZE,
    RANK_FEATURES,
)
from rummy_v2.state import NUM_PLAYERS

_SOURCE = Path(__file__).with_name("sim.cpp")
_lib: ctypes.CDLL | None = None


def compile_library(source: Path) -> ctypes.CDLL:
    """Compile `source` into build/ next to it, unless it is already there."""
    build = source.with_name("build")
    tag = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    target = build / f"{source.stem}-{tag}.so"
    if not target.exists():
        build.mkdir(exist_ok=True)
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=build)
        os.close(fd)
        compiler = os.environ.get("CXX", "c++")
        base = [compiler, "-O3", "-std=c++17", "-shared", "-fPIC"]
        # Apple's compiler has no OpenMP; it only speeds up `observe`.
        for flags in (["-fopenmp"], []):
            done = subprocess.run(
                [*base, *flags, str(source), "-o", tmp], capture_output=True, text=True
            )
            if done.returncode == 0:
                break
        else:
            os.unlink(tmp)
            raise RuntimeError(f"could not compile {source}:\n{done.stderr}")
        os.replace(tmp, target)
    return ctypes.CDLL(str(target))


def _load() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    lib = compile_library(_SOURCE)
    lib.sim_new.restype = ctypes.c_void_p
    lib.sim_new.argtypes = [
        ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.sim_free.argtypes = [ctypes.c_void_p]
    lib.sim_load.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.sim_observe.argtypes = [ctypes.c_void_p] * 5
    lib.sim_step.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int]
    lib.sim_step.restype = ctypes.c_int
    sizes = np.zeros(5, dtype=np.int32)
    lib.sim_sizes(ctypes.c_void_p(sizes.ctypes.data))
    expected = [RANK_FEATURES, GLOBAL_FEATURES, OBS_SIZE, EXTRA_SIZE, NUM_ACTIONS]
    if sizes.tolist() != expected:
        raise RuntimeError(f"layout.py {expected} != sim.cpp {sizes.tolist()}")
    _lib = lib
    return lib


class BatchSim:
    """`n` independent games. After each `observe` the arrays `obs`, `extra`,
    `mask` and `seat` describe the decision pending in each game; after each
    `step`, `done` and `score` describe any game that just ended."""

    def __init__(
        self,
        n: int,
        seed: int = 0,
        *,
        skip_forced: bool = True,
        no_shuffle: bool = False,
        max_steps: int = 1200,
    ) -> None:
        self._lib = _load()
        self.n = n
        self._handle = self._lib.sim_new(n, seed, skip_forced, no_shuffle, max_steps)
        self.obs = np.zeros((n, OBS_SIZE), dtype=np.int8)
        self.extra = np.zeros((n, EXTRA_SIZE), dtype=np.int8)
        self.mask = np.zeros((n, NUM_ACTIONS), dtype=np.bool_)
        self.seat = np.zeros(n, dtype=np.int32)
        self.done = np.zeros(n, dtype=np.uint8)
        self.score = np.zeros((n, NUM_PLAYERS), dtype=np.int32)

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle is not None:
            self._lib.sim_free(handle)
            self._handle = None

    def load_deck(self, i: int, deck: list[int]) -> None:
        """Restart game `i` from an explicit deal order of 108 buckets."""
        arr = np.asarray(deck, dtype=np.uint8)
        if arr.shape != (108,):
            raise ValueError("deck must have 108 cards")
        self._lib.sim_load(self._handle, i, arr.ctypes.data)

    def observe(self) -> None:
        self._lib.sim_observe(
            self._handle,
            self.obs.ctypes.data,
            self.extra.ctypes.data,
            self.mask.ctypes.data,
            self.seat.ctypes.data,
        )

    def step(self, actions: np.ndarray, redeal: bool = True) -> None:
        arr = np.ascontiguousarray(actions, dtype=np.int32)
        if arr.shape != (self.n,):
            raise ValueError(f"expected {self.n} actions, got shape {arr.shape}")
        bad = self._lib.sim_step(
            self._handle,
            arr.ctypes.data,
            self.done.ctypes.data,
            self.score.ctypes.data,
            redeal,
        )
        if bad:
            raise ValueError(f"{bad} illegal actions")
