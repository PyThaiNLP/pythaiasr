# -*- coding: utf-8 -*-
# Long-form audio windowing for VISAI OpenSpeech forced alignment, ported from the VISAI OpenSpeech inference server
# (https://github.com/visai-ai/visai-openspeech-inference-server, speech_server/audio.py: _frame_db, _cut_offset,
# windows, Windower), licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# The code is unchanged, so `align` cuts audio exactly where the server does (including the end balancing of a short
# last window). `transcribe` keeps its own windowing (visai_openspeech._split_long_audio).
"""Long audio is cut into windows of at most `max_seconds` (default 30 s): each cut sits at the centre of the longest
low-energy run (>= 200 ms) between `min_seconds` and `max_seconds` from the window start, or at the quietest 100 ms if
there is no such run. A last window shorter than 4 s is merged into the previous one when the two fit in `max_seconds`,
else the two are re-cut at the quietest point near their middle."""
from __future__ import annotations

from __future__ import annotations

try:
    import numpy as np
except ImportError:
    np = None

SR = 16000


def _frame_db(x: np.ndarray, hop: int) -> np.ndarray:
    n = len(x) // hop
    if n == 0:
        return np.zeros(0, np.float32)
    e = (x[: n * hop].reshape(n, hop).astype(np.float64) ** 2).mean(1)
    return (10 * np.log10(e + 1e-10)).astype(np.float32)


def _cut_offset(seg: np.ndarray, min_run_ms: int = 200, info: dict | None = None) -> int:
    """Frame index (10 ms frames) inside a search region at the centre of its longest low-energy run (frames at or
    below the region's 20th percentile, run >= min_run_ms), else at the quietest 100 ms (counted in info)."""
    thr = np.percentile(seg, 20) if len(seg) else -100.0
    low = seg <= thr
    best_len, best_mid, run = 0, None, 0
    for i, v in enumerate(low):
        run = run + 1 if v else 0
        if run > best_len:
            best_len, best_mid = run, i - run // 2
    if best_mid is None or best_len * 10 < min_run_ms:
        if info is not None:
            info["fallback"] = info.get("fallback", 0) + 1
        k = 10
        sm = np.convolve(seg, np.ones(k) / k, mode="same") if len(seg) >= k else seg
        best_mid = int(np.argmin(sm))
    return int(best_mid)


def windows(x: np.ndarray, max_seconds: float = 30.0, min_seconds: float = 20.0, sr: int = SR,
            min_run_ms: int = 200, cut_fn=None) -> list[tuple[int, int]]:
    """[start, end) sample ranges covering x, each at most max_seconds long (whole-array version of Windower)."""
    w = Windower(max_seconds, min_seconds, sr, min_run_ms, cut_fn=cut_fn)
    out = [(a, a + len(seg)) for a, seg in w.feed(x)]
    out += [(a, a + len(seg)) for a, seg in w.flush()]
    return out


class Windower:
    """Incremental long-form cutter: feed() audio blocks as they are decoded, get (start_sample, window) pairs as soon
    as a cut is decided; flush() at the end. The decision for a window only looks at its own [min, max] search region
    (frames aligned to sample 0), and RAM holds at most two windows plus a block. One decided window is held back so
    the end of the file can be balanced: a tail shorter than `min_tail_seconds` is merged into the previous window when
    the two fit in max_seconds, else the two are re-cut at the quietest point near their middle (no tiny last window).
    `stats`: cuts, fallback (quietest-100 ms cuts), tail merges / re-cuts."""

    def __init__(self, max_seconds: float = 30.0, min_seconds: float = 20.0, sr: int = SR, min_run_ms: int = 200,
                 min_tail_seconds: float = 4.0, cut_fn=None):
        self.W, self.sr, self.hop, self.run_ms = int(max_seconds * sr), sr, sr // 100, min_run_ms
        self.lo = max(1, int(min(min_seconds, max_seconds * 0.67) * 100))
        self.hi = int(max_seconds * 100)
        self.tail = int(min_tail_seconds * sr)
        self.buf = np.zeros(0, np.float32)
        self.start = 0                                 # absolute sample index of buf[0]
        self.pending = None                            # the last decided window, held back for end balancing
        self.stats = {"cuts": 0, "fallback": 0, "tail_merge": 0, "tail_recut": 0, "model_cut": 0}
        self.cut_fn = cut_fn                           # (window audio, lo sample, hi sample) -> cut sample or None

    def feed(self, block: np.ndarray):
        self.buf = np.concatenate([self.buf, np.asarray(block, np.float32)]) if len(self.buf) else \
            np.asarray(block, np.float32)
        while len(self.buf) > self.W:
            cut = None
            if self.cut_fn is not None:
                cut = self.cut_fn(self.buf[: self.W], self.lo * self.hop, self.hi * self.hop)
                if cut is not None:
                    self.stats["model_cut"] += 1
                    cut = int(cut) // self.hop * self.hop
            if cut is None:
                db = _frame_db(self.buf[: (self.hi + 1) * self.hop], self.hop)
                cut = (self.lo + _cut_offset(db[self.lo: self.hi], self.run_ms, self.stats)) * self.hop
            cut = min(max(cut, self.sr), self.W)
            self.stats["cuts"] += 1
            if self.pending is not None:
                yield self.pending
            self.pending = (self.start, self.buf[:cut])
            self.buf = self.buf[cut:]
            self.start += cut

    def flush(self):
        rest = self.buf
        self.buf = np.zeros(0, np.float32)
        if self.pending is None:
            if len(rest):
                yield self.start, rest
            return
        a, prev = self.pending
        self.pending = None
        if 0 < len(rest) < self.tail:
            both = np.concatenate([prev, rest])
            if len(both) <= self.W:
                self.stats["tail_merge"] += 1
                yield a, both
                return
            # re-cut the two at the quietest 100 ms within +-5 s of their middle
            db = _frame_db(both, self.hop)
            mid, half = len(db) // 2, 500
            lo = max(1, mid - half)
            seg = db[lo: mid + half]
            k = 10
            sm = np.convolve(seg, np.ones(k) / k, mode="same") if len(seg) >= k else seg
            cut = (lo + int(np.argmin(sm))) * self.hop
            self.stats["tail_recut"] += 1
            yield a, both[:cut]
            yield a + cut, both[cut:]
            return
        yield a, prev
        if len(rest):
            yield self.start, rest
