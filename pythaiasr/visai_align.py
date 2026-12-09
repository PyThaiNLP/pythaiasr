# -*- coding: utf-8 -*-
# Forced alignment for VISAI OpenSpeech, ported from the VISAI OpenSpeech inference server
# (https://github.com/visai-ai/visai-openspeech-inference-server, speech_server/align.py),
# licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# The algorithm and its behaviour are unchanged; only the imports, the module references in docstrings and the
# error messages were adapted for PyThaiASR.
"""Forced alignment of a given transcript to audio with the model's CTC head.

The transcript is tokenized with the model's own SentencePiece tokenizer (the whole text at once), and every token
is mapped back to the characters of the original text it covers. The CTC log-probabilities of the audio (computed by the engine) and the
token rows go through a Viterbi forced alignment (viterbi below); each token gets the frames it occupies.

Character times are interpolated: the CTC head emits sub-word tokens (several characters each), so inside a token
the characters share its time span evenly. Combining marks (Thai vowel and tone marks above or below, Unicode
category M) take the time of the character they sit on. With 80 ms frames, character times are good to about one
frame; they are meant for highlighting, cutting and search, not for phonetics.

Pure functions only (no ONNX): VisaiOpenSpeechOffline.align (visai_openspeech.py) supplies the log-probabilities.
"""
from __future__ import annotations

import bisect
import re
import unicodedata

try:
    import numpy as np
except ImportError:
    np = None

_BYTE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")
LEVELS = ("word", "char", "token")
CHAR_S = 0.1          # how long one written character may stretch a token past its CTC spike (s)


class AlignError(ValueError):
    """The transcript cannot be aligned to this audio (empty, impossible for its length, or too long)."""


def _is_text_char(c: str) -> bool:
    """A character the CTC head is trained to emit a token for: a letter, a number or a combining mark. Punctuation,
    symbols and whitespace are aligned only when `punct` is kept."""
    return unicodedata.category(c)[0] in ("L", "N", "M")


def _word_spans(text: str) -> list[tuple[int, int]]:
    """Whitespace-separated chunks of the original text as [start, end) character offsets."""
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


_KEEP_INSIDE_WORD = {"'", "\u2019", "-"}   # apostrophes and hyphens between letters are part of the word


def spoken_view(text: str) -> tuple[str, list[int]]:
    """The transcript without punctuation and symbols (what the model writes when it transcribes speech), and the
    index in `text` of each character kept. Apostrophes and hyphens between two letters stay ("don't", "e-mail").
    Used when punctuation is not aligned, so a piece that fuses a letter with punctuation (an abbreviation such as
    "ม.") never puts the punctuation into the alignment target."""
    keep = []
    for i, c in enumerate(text):
        cat = unicodedata.category(c)[0]
        if cat not in ("P", "S"):
            keep.append(i)
        elif (c in _KEEP_INSIDE_WORD and 0 < i < len(text) - 1 and unicodedata.category(text[i - 1])[0] == "L"
              and unicodedata.category(text[i + 1])[0] == "L"):
            keep.append(i)
    return "".join(text[i] for i in keep), keep


def from_view(text: str, view_map: list[int], chars: list[dict] | None, toks: list[dict]) -> list[dict] | None:
    """Map alignment results on a spoken_view back to the original text: character indices and token spans move to
    their original offsets, and each dropped punctuation / symbol character is added unaligned, as a zero-length
    point at the end of the aligned character before it (or the start of the one after, at the beginning)."""
    n = len(view_map)
    for t in toks:
        a, b = t["char_start"], t["char_end"]
        t["char_start"] = view_map[a] if a < n else len(text)
        t["char_end"] = view_map[b - 1] + 1 if b > a else t["char_start"]
    out = {}
    if chars is None:                           # token level only: spans remapped, no characters wanted
        return None
    for c in chars:
        c["index"] = view_map[c["index"]]
        out[c["index"]] = c
    kept, k, prev_end = set(view_map), 0, None   # one pass: k walks the aligned characters in text order
    order = sorted(out)
    for i, ch in enumerate(text):
        while k < len(order) and order[k] < i:
            prev_end = out[order[k]]["end"]
            k += 1
        if i in kept or ch.isspace():
            continue
        at = prev_end if prev_end is not None else (out[order[k]]["start"] if k < len(order) else None)
        out[i] = {"char": ch, "index": i, "start": at, "end": at, "aligned": False}
    return [out[i] for i in sorted(out)]


def _tokenize_proto(sp, text: str) -> list[dict]:
    """Map a whole-text SentencePiece proto's UTF-8 byte offsets back to Python character offsets. This is the
    normalization-safe fallback. SentencePiece gives the last byte piece of a fallback character its full surface;
    all byte pieces in that run are assigned the same character span."""
    try:
        proto = sp.encode(text, return_type="proto")
    except ImportError:                       # sentencepiece's proto output needs the protobuf package
        raise AlignError("this transcript has characters that cannot be mapped back to the text (install the "
                         "protobuf package, or remove or replace unusual characters)") from None
    byte_offsets = [0]
    for c in text:
        byte_offsets.append(byte_offsets[-1] + len(c.encode("utf-8")))

    def char_offset(n: int) -> tuple[int, bool]:
        i = bisect.bisect_left(byte_offsets, int(n))
        return min(i, len(text)), i < len(byte_offsets) and byte_offsets[i] == n

    out, pending = [], []

    def flush_bytes() -> None:
        if not pending:
            return
        a, exact_a = char_offset(pending[0][1])
        b, exact_b = char_offset(max(p[2] for p in pending))
        for i, _, _ in pending:
            t = {"id": i, "char_start": a, "char_end": b}
            if not exact_a or not exact_b or b <= a:
                t["approx"] = True
            out.append(t)
        pending.clear()

    for p in proto.pieces:
        i = int(p.id)
        if sp.is_byte(i):
            pending.append((i, int(p.begin), int(p.end)))
            if p.end > pending[0][1]:
                flush_bytes()
            continue
        flush_bytes()
        a, exact_a = char_offset(p.begin)
        b, exact_b = char_offset(p.end)
        # The surface of a piece beginning with the word marker includes the preceding spaces. Token character
        # spans, like the fast path below, exclude that separator.
        while a < b and text[a].isspace():
            a += 1
        t = {"id": i, "char_start": a, "char_end": b}
        if not exact_a or not exact_b:
            t["approx"] = True
        out.append(t)
    flush_bytes()
    return out


def tokenize(sp, text: str) -> list[dict]:
    """The transcript as the model's tokens, each with the [char_start, char_end) span of the original text it
    covers. The whole transcript is encoded at once: tabs, newlines and other non-space separators can change the
    SentencePiece sequence, so encoding whitespace chunks independently is not equivalent. A token that is only the
    word-start marker covers no characters. Byte-fallback tokens for one Unicode character all cover that character.
    The common identity-normalized path is mapped without a proto; tokenizer normalization falls back to its original
    text byte offsets."""
    ids = [int(i) for i in sp.encode(text)]
    out, pending, pos = [], [], 0
    for i in ids:
        piece = sp.id_to_piece(i)
        m = _BYTE.match(piece) if sp.is_byte(i) else None
        if m:
            pending.append((i, int(m.group(1), 16)))
            try:
                ch = bytes(v for _, v in pending).decode("utf-8")
            except UnicodeDecodeError:
                if len(pending) <= 4:
                    continue
                return _tokenize_proto(sp, text)
            n = len(ch)
            if text[pos:pos + n] != ch:
                return _tokenize_proto(sp, text)
            for j, _ in pending:
                out.append({"id": j, "char_start": pos, "char_end": pos + n})
            pos += n
            pending = []
            continue
        if pending or i == sp.unk_id():
            return _tokenize_proto(sp, text)
        if "▁" in piece:
            # SentencePiece's meta-space represents U+0020. Other Unicode whitespace is retained by this model as
            # byte fallback and must not be skipped here.
            while pos < len(text) and text[pos] == " ":
                pos += 1
        s = piece.replace("▁", "")
        if s and text[pos:pos + len(s)] != s:
            return _tokenize_proto(sp, text)
        out.append({"id": i, "char_start": pos, "char_end": min(len(text), pos + len(s))})
        pos = min(len(text), pos + len(s))
    if pending or any(c != " " for c in text[pos:]):
        return _tokenize_proto(sp, text)
    return out


def alignable(toks: list[dict], text: str, ctc_row: dict, punct: bool) -> list[int]:
    """Indices of the tokens that take part in the Viterbi: they have a CTC head row, and (unless `punct`) they
    cover at least one letter, number or mark, or are a word-start marker the model writes between words."""
    keep = []
    word_has_text = {a: any(_is_text_char(c) for c in text[a:b]) for a, b in _word_spans(text)}
    for k, t in enumerate(toks):
        if ctc_row.get(t["id"], -1) <= 0:
            continue
        s = text[t["char_start"]:t["char_end"]]
        # Keep an empty word marker only for a chunk that has speech-like text. Otherwise an emoji- or
        # punctuation-only transcript would report a successful alignment and score based on the marker alone.
        marker = not s and word_has_text.get(t["char_start"], False)
        if marker or any(_is_text_char(c) for c in s) or (punct and any(not c.isspace() for c in s)):
            keep.append(k)
    return keep


def min_frames(rows: list[int]) -> int:
    """Frames a CTC path needs for these head rows: one per token, plus a blank between equal neighbours."""
    return len(rows) + sum(1 for x, y in zip(rows, rows[1:]) if x == y)


def viterbi(lp: np.ndarray, rows) -> tuple[np.ndarray, np.ndarray, bool]:
    """CTC Viterbi forced alignment, the same path and tie breaks as the inference server's ctc_align_np, without
    its (T, S) float emission table: emissions are gathered per frame, so memory is the int8 back-pointer table only
    (T x S bytes, S = 2U + 1). Returns (first, last) frame of each token and ok."""
    if np is None:
        raise ImportError("numpy is required for viterbi alignment. Install it with: pip install numpy")
    lp = np.asarray(lp, np.float32)
    T = lp.shape[0]
    tgt = np.asarray(rows, np.int64)
    U = len(tgt)
    if T == 0 or U == 0:
        return np.full(U, -1), np.full(U, -1), False
    S = 2 * U + 1
    ext = np.zeros(S, np.int64)
    ext[1::2] = tgt
    neg = np.float32(-np.inf)
    skip = np.zeros(S, bool)
    if S > 2:
        skip[2:] = (ext[2:] != 0) & (ext[2:] != ext[:-2])
    alpha = np.full(S, neg, np.float32)
    alpha[0] = lp[0, ext[0]]
    alpha[1] = lp[0, ext[1]]
    # For equal candidates, the reference implementation's argmax chooses stay, then step, then jump. Strict
    # comparisons preserve those tie breaks without materializing a (3, S) candidate array on every frame.
    bp = np.zeros((T, S), np.int8)
    for t in range(1, T):
        best = alpha.copy()
        bt = bp[t]
        better = alpha[:-1] > best[1:]
        best[1:][better] = alpha[:-1][better]
        bt[1:][better] = 1
        better = skip[2:] & (alpha[:-2] > best[2:])
        best[2:][better] = alpha[:-2][better]
        bt[2:][better] = 2
        alpha = best + lp[t, ext]
    a_last, a_tok = alpha[2 * U], alpha[2 * U - 1]
    s = 2 * U - 1 if a_tok > a_last else 2 * U
    if not np.isfinite(max(a_last, a_tok)):
        return np.full(U, -1), np.full(U, -1), False
    first, last = np.full(U, T, np.int64), np.full(U, -1, np.int64)
    for t in range(T - 1, -1, -1):
        if s % 2 == 1:
            j = (s - 1) // 2
            first[j] = min(first[j], t)
            last[j] = max(last[j], t)
        s -= int(bp[t, s])
    return first, last, True


def token_times(toks, keep, first, last, lp, rows, t0: np.ndarray, t1: np.ndarray, text: str):
    """Fill each token's start / end (seconds) and score (mean probability of its row over its CTC spike frames).
    Tokens outside the alignment take the previous aligned token's end (or the next one's start) and aligned False.
    `t0` / `t1` are frame start / end times, clipped to their audio windows; `text` is the original transcript."""
    for t in toks:
        t.update(start=None, end=None, aligned=False, score=None)
    for j, k in enumerate(keep):
        a, b = int(first[j]), int(last[j])
        t = toks[k]
        t["start"], t["end"], t["aligned"] = float(t0[a]), float(t1[b]), True
        t["score"] = float(np.exp(lp[a:b + 1, rows[j]]).mean())
    # CTC fires one short spike per token (usually 1-2 frames near its start) and marks the rest of the sound as
    # blank, so a spike alone squeezes a whole sub-word into 80 ms. Each token with text is extended towards the next
    # token's start, by at most CHAR_S per character it writes (a pause longer than that stays a gap).
    al_idx = list(keep)
    audio_end = float(t1[-1])
    nxt_start, later = [None] * len(al_idx), None    # the next aligned token's later start, one backward pass
    for q in range(len(al_idx) - 1, -1, -1):
        s0 = toks[al_idx[q]]["start"]
        if later is not None and later > s0:
            nxt_start[q] = later
        elif q + 1 < len(al_idx):
            nxt_start[q] = nxt_start[q + 1]
        later = s0
    for q, k in enumerate(al_idx):
        t = toks[k]
        n = sum(1 for c in text[t["char_start"]:t["char_end"]] if not c.isspace() and unicodedata.category(c)[0] != "M")
        if n == 0:
            continue
        nxt = nxt_start[q]
        want = min(t["start"] + max(t["end"] - t["start"], n * CHAR_S), audio_end)
        t["end"] = max(t["end"], min(want, nxt) if nxt is not None else want)
    prev = None
    for t in toks:
        if t["aligned"]:
            prev = t["end"]
        elif prev is not None:
            t["start"] = t["end"] = prev
    nxt = None
    for t in reversed(toks):
        if t["aligned"]:
            nxt = t["start"]
        elif t["start"] is None and nxt is not None:
            t["start"] = t["end"] = nxt


def char_times(text: str, toks: list[dict]) -> list[dict]:
    """Per character of the original text (whitespace left out): start / end interpolated inside its token(s).
    Combining marks share the time of their base character. A character covered by several tokens (byte fallback)
    spans all of them."""
    span = {}                                   # char index -> [start, end, aligned]
    by_tok = {}
    for t in toks:
        if t["start"] is None or t["char_end"] <= t["char_start"]:
            continue
        by_tok.setdefault((t["char_start"], t["char_end"]), []).append(t)
    for (cs, ce), ts in by_tok.items():
        s0, e0 = min(t["start"] for t in ts), max(t["end"] for t in ts)
        al = any(t["aligned"] for t in ts)
        idx = [i for i in range(cs, ce) if not text[i].isspace()]
        base = [i for i in idx if unicodedata.category(text[i])[0] != "M"] or idx
        n = len(base)
        for q, i in enumerate(base):
            a, b = s0 + (e0 - s0) * q / n, s0 + (e0 - s0) * (q + 1) / n
            if i in span:
                span[i] = [min(span[i][0], a), max(span[i][1], b), span[i][2] or al]
            else:
                span[i] = [a, b, al]
        last = None
        for i in idx:                           # marks: the time of the base before them (or after, at the start)
            if i in span and unicodedata.category(text[i])[0] != "M":
                last = span[i]
            elif last is not None:
                span[i] = list(last)
        first_base = next((span[i] for i in idx if i in span), None)
        for i in idx:
            if i not in span and first_base is not None:
                span[i] = list(first_base)
    # A combining mark may be a byte-fallback token (or its own ordinary piece), hence have a different token span
    # from its base. Apply the documented base-time rule across token boundaries too, without crossing whitespace.
    leading, last_base = [], None
    for i, c in enumerate(text):
        if c.isspace():
            leading, last_base = [], None
        elif unicodedata.category(c)[0] != "M":
            if unicodedata.category(c)[0] in ("L", "N") and i in span:   # a letter or number carries its marks
                for j in leading:
                    if j in span:
                        span[j] = [span[i][0], span[i][1], span[i][2] or span[j][2]]
                leading, last_base = [], i
            else:                               # punctuation / symbols carry no marks: marks after them stay
                leading, last_base = [], None
        elif last_base is not None and last_base in span and i in span:
            span[i] = [span[last_base][0], span[last_base][1], span[last_base][2] or span[i][2]]
        else:
            leading.append(i)
    return [{"char": text[i], "index": i, "start": round(span[i][0], 3), "end": round(span[i][1], 3),
             "aligned": bool(span[i][2])} for i in sorted(span)]


def word_times(text: str, chars: list[dict]) -> list[dict]:
    """Whitespace-separated words of the original text with the span of their characters' times."""
    by_i = {c["index"]: c for c in chars}
    out = []
    for a, b in _word_spans(text):
        cs = [by_i[i] for i in range(a, b) if i in by_i]
        al = [c for c in cs if c["aligned"]]
        use = [c for c in (al or cs) if c["start"] is not None]
        out.append({"text": text[a:b], "char_start": a, "char_end": b,
                    "start": min(c["start"] for c in use) if use else None,
                    "end": max(c["end"] for c in use) if use else None, "aligned": bool(al)})
    return out


def parse_levels(v: str | None) -> tuple[str, ...]:
    """level=word,char,token (any of them; default word,char)."""
    if v is None:
        return ("word", "char")
    lv = tuple(dict.fromkeys(x.strip().lower() for x in v.split(",") if x.strip()))
    if not lv or any(x not in LEVELS for x in lv):
        raise ValueError(f"level must be a comma list of {list(LEVELS)}")
    return lv
