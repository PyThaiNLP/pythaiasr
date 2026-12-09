# -*- coding: utf-8 -*-
import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from pythaiasr import AlignError, VisaiOpenSpeechOffline, align, get_pythaiasr_path
from pythaiasr import visai_align as al
from pythaiasr.visai_openspeech import _align_levels

TEST_WAV_FILE = os.path.join(os.path.dirname(__file__), "test.wav")


class FakeSP:
    """A tiny SentencePiece stand-in: the given pieces plus byte fallback (<0x00> .. <0xFF>), greedy longest match,
    a word-start marker in front of the text and of every space-separated word (like SentencePiece)."""

    def __init__(self, pieces):
        self.pieces = ["<unk>"] + [f"<0x{b:02X}>" for b in range(256)] + list(pieces)
        self.index = {p: i for i, p in enumerate(self.pieces) if i > 256}

    def unk_id(self):
        return 0

    def is_byte(self, i):
        return 1 <= int(i) <= 256

    def id_to_piece(self, i):
        return self.pieces[int(i)]

    def get_piece_size(self):
        return len(self.pieces)

    def encode(self, text, return_type=None):
        s = "▁" + text.replace(" ", "▁")
        out, i = [], 0
        while i < len(s):
            for j in range(len(s), i, -1):
                if s[i:j] in self.index:
                    out.append(self.index[s[i:j]])
                    i = j
                    break
            else:
                out.extend(1 + b for b in s[i].encode("utf-8"))
                i += 1
        return out


def _lp(path, n_rows, hi=0.9):
    """Log-probs (T, n_rows) whose best row at frame t is path[t]."""
    lo = (1.0 - hi) / (n_rows - 1)
    m = np.full((len(path), n_rows), np.log(lo), np.float32)
    for t, r in enumerate(path):
        m[t, r] = np.log(hi)
    return m


def _spans(text, toks):
    return [text[t["char_start"]:t["char_end"]] for t in toks]


class TestSpokenView(unittest.TestCase):
    def test_punctuation_dropped_inside_words_kept(self):
        view, keep = al.spoken_view("ม. ราม, don't e-mail!")
        self.assertEqual(view, "ม ราม don't e-mail")
        self.assertEqual("".join("ม. ราม, don't e-mail!"[i] for i in keep), view)

    def test_thai_marks_kept(self):
        text = "น้ำใจ ที่ดี"
        view, keep = al.spoken_view(text)
        self.assertEqual(view, text)
        self.assertEqual(keep, list(range(len(text))))


class TestTokenize(unittest.TestCase):
    def test_english(self):
        sp = FakeSP(["▁hello", "▁wor", "ld"])
        text = "hello world"
        toks = al.tokenize(sp, text)
        self.assertEqual(_spans(text, toks), ["hello", "wor", "ld"])

    def test_thai_with_combining_marks_and_byte_fallback(self):
        # "น้ำ" is a piece; "ใจ" is not in the vocabulary, so each of its characters is 3 UTF-8 byte tokens
        sp = FakeSP(["▁น้ำ", "▁"])
        text = "น้ำ ใจ"
        toks = al.tokenize(sp, text)
        self.assertEqual(_spans(text, toks)[0], "น้ำ")
        byte_toks = [t for t in toks if sp.is_byte(t["id"])]
        self.assertEqual(len(byte_toks), 6)
        self.assertEqual(_spans(text, byte_toks), ["ใ"] * 3 + ["จ"] * 3)

    def test_mixed_thai_english(self):
        sp = FakeSP(["▁วง", "▁Aero", "smith"])
        text = "วง Aerosmith"
        toks = al.tokenize(sp, text)
        self.assertEqual(_spans(text, toks), ["วง", "Aero", "smith"])


class TestTimes(unittest.TestCase):
    def test_char_times_combining_marks_share_base_time(self):
        text = "น้ำ"  # น (letter), mark above, sara am (letter)
        toks = [{"id": 900, "char_start": 0, "char_end": 3, "start": 1.0, "end": 1.2, "aligned": True}]
        chars = al.char_times(text, toks)
        by = {c["char"]: c for c in chars}
        self.assertEqual((by["น"]["start"], by["น"]["end"]), (1.0, 1.1))
        self.assertEqual((by["้"]["start"], by["้"]["end"]), (1.0, 1.1))
        self.assertEqual((by["ำ"]["start"], by["ำ"]["end"]), (1.1, 1.2))

    def test_word_times(self):
        text = "ab cd"
        chars = [{"char": c, "index": i, "start": 0.1 * i, "end": 0.1 * i + 0.1, "aligned": True}
                 for i, c in enumerate(text) if c != " "]
        words = al.word_times(text, chars)
        self.assertEqual([w["text"] for w in words], ["ab", "cd"])
        self.assertAlmostEqual(words[0]["start"], 0.0)
        self.assertAlmostEqual(words[1]["end"], 0.5)

    def test_levels(self):
        self.assertEqual(al.parse_levels(None), ("word", "char"))
        self.assertEqual(al.parse_levels("token, word"), ("token", "word"))
        self.assertEqual(_align_levels(["char", "char"]), ("char",))
        with self.assertRaises(ValueError):
            al.parse_levels("words")
        with self.assertRaises(ValueError):
            _align_levels([])


class TestViterbi(unittest.TestCase):
    def test_known_path(self):
        # frames: blank, A, A, blank, B, blank  ->  A on frames 1..2, B on frame 4
        lp = _lp([0, 1, 1, 0, 2, 0], 3)
        first, last, ok = al.viterbi(lp, [1, 2])
        self.assertTrue(ok)
        self.assertEqual(first.tolist(), [1, 4])
        self.assertEqual(last.tolist(), [2, 4])

    def test_repeated_token_needs_a_blank(self):
        self.assertEqual(al.min_frames([1, 1]), 3)
        lp = _lp([1, 0, 1], 2)
        first, last, ok = al.viterbi(lp, [1, 1])
        self.assertTrue(ok)
        self.assertEqual(first.tolist(), [0, 2])
        _, _, ok = al.viterbi(lp[:2], [1, 1])  # too few frames: no CTC path exists
        self.assertFalse(ok)


# Engine-level tests with mocked ONNX sessions (no model download): a vocabulary of a blank row and 3 tokens.
_IDS = {"▁hello": 900, "▁world": 901, "▁again": 902}


def _engine_spec():
    return {
        "frontend": {"sample_rate": 16000, "hop_length": 160, "n_fft": 512, "n_mels": 80},
        "encoder": {"subsampling": 8},
        "decoder": {"n_layers": 2, "max_prompt_pos": 64, "max_text_pos": 512},
        "vocab": {"blank": 0, "pad": 1, "eot": 3, "text0": 888, "ids": {}, "ctc_ids": [0, 900, 901, 902]},
    }


class _SPWithIds(FakeSP):
    def __init__(self):
        super().__init__([])
        self.pieces = ["<unk>"] + [f"<0x{b:02X}>" for b in range(256)] + [""] * (903 - 257)
        for p, i in _IDS.items():
            self.pieces[i] = p
        self.index = dict(_IDS)


class TestEngineAlignMocked(unittest.TestCase):
    def _engine(self, path):
        """An offline engine whose encoder gives one frame per 80 ms and whose CTC head follows `path`."""
        tmpdir = self._tmp.name
        sp_stub = MagicMock()
        sp_stub._sp = _SPWithIds()
        sp_stub.vocab_size = sp_stub._sp.get_piece_size()
        sp_stub.id_to_piece.side_effect = sp_stub._sp.id_to_piece
        with patch("pythaiasr.visai_openspeech._make_ort_session", return_value=MagicMock()), patch(
            "pythaiasr.visai_openspeech.SentencePieceDecoder", return_value=sp_stub
        ):
            eng = VisaiOpenSpeechOffline(model_dir=tmpdir, precision="int4", mode="ctc", device="cpu")
        lp_full = _lp(path, 4)

        def enc_run(names, feeds):
            n = int(feeds["audio_lens"][0]) // 1280
            return [np.zeros((1, n, 4), np.float32), np.array([n], np.int64)]

        eng.enc_sess = MagicMock()
        eng.enc_sess.run.side_effect = enc_run
        eng.ctc_lp_sess = MagicMock()
        eng.ctc_lp_sess.run.side_effect = lambda names, feeds: [lp_full[None, : feeds["enc"].shape[1]]]
        return eng

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        with open(os.path.join(self._tmp.name, "spec.json"), "w", encoding="utf-8") as f:
            json.dump(_engine_spec(), f)
        for name in ("tokenizer.model", "encoder5_ctc.int4.onnx"):
            open(os.path.join(self._tmp.name, name), "wb").close()

    def tearDown(self):
        self._tmp.cleanup()

    def test_align_known_path(self):
        # 8 frames (0.64 s): blank, hello, hello, blank, blank, world, blank, blank
        eng = self._engine([0, 1, 1, 0, 0, 2, 0, 0])
        res = eng.align(np.zeros(8 * 1280, np.float32), "hello world", levels="word,char,token")
        self.assertTrue(res["ok"])
        self.assertEqual(res["windows"], 1)
        self.assertEqual(res["tokens_aligned"], 2)
        self.assertEqual([(w["text"], w["start"], w["end"]) for w in res["words"]],
                         [("hello", 0.08, 0.4), ("world", 0.4, 0.64)])
        self.assertEqual([t["text"] for t in res["tokens"]], [" hello", " world"])
        self.assertAlmostEqual(res["score"], 0.9, places=3)
        self.assertEqual(len(res["chars"]), 10)

    def test_align_punctuation_on_and_off(self):
        eng = self._engine([0, 1, 1, 0, 0, 2, 0, 0])
        audio = np.zeros(8 * 1280, np.float32)
        res = eng.align(audio, "hello, world!")
        commas = [c for c in res["chars"] if c["char"] in ",!"]
        self.assertEqual(len(commas), 2)
        self.assertTrue(all(not c["aligned"] and c["start"] == c["end"] for c in commas))
        self.assertEqual([w["text"] for w in res["words"]], ["hello,", "world!"])
        # punct=True: "," and "!" are byte tokens with no CTC row in this vocabulary, so they stay unaligned
        res_p = eng.align(audio, "hello, world!", punct=True, levels=("token",))
        self.assertEqual(res_p["tokens_aligned"], 2)
        self.assertEqual(set(res_p), {"ok", "frame_seconds", "windows", "score", "tokens_aligned",
                                      "tokens_unaligned", "tokens"})

    def test_align_errors(self):
        eng = self._engine([0, 1, 0, 2, 0])
        audio = np.zeros(5 * 1280, np.float32)
        with self.assertRaises(AlignError):
            eng.align(audio, "   ")
        with self.assertRaises(AlignError):
            eng.align(audio, "?!")
        with self.assertRaisesRegex(AlignError, "needs at least"):
            # 6 tokens need 6 frames; the audio has 5 (impossible alignment)
            eng.align(audio, "hello world again hello world again")
        eng.align_max_mb = 1e-6
        with self.assertRaisesRegex(AlignError, "too long to align"):
            eng.align(audio, "hello world")

    def test_top_level_rejects_other_models(self):
        with self.assertRaises(ValueError):
            align(np.zeros(16000, np.float32), "สวัสดี", model="visai_openspeech_streaming")


class TestVisaiAlignRealModel(unittest.TestCase):
    def test_real_align_test_wav(self):
        """Align tests/test.wav with the real offline model if its files are cached; skipped otherwise."""
        try:
            import sentencepiece  # noqa: F401
        except ImportError:
            self.skipTest("sentencepiece not installed")
        cache_dir = os.path.join(get_pythaiasr_path(), "visai-openspeech-offline-flash-preview-onnx")
        need = ["encoder5.fp32.onnx", "ctc_lp.fp32.onnx", "cross_kv3.fp32.onnx", "dec_prefill_argmax.fp32.onnx",
                "dec_lean_argmax.fp32.onnx", "spec.json", "tokenizer.model"]
        if not (os.path.exists(TEST_WAV_FILE) and all(os.path.exists(os.path.join(cache_dir, f)) for f in need)):
            self.skipTest("VISAI OpenSpeech offline model cache or test.wav not present; skipping live alignment test.")

        import pythaiasr
        import soundfile as sf

        text = "และนี่ เป็นการทดสอบ เสียงภาษาไทย"
        saved = (pythaiasr._model, pythaiasr._model_name)  # align() shares asr()'s model cache: restore it after
        try:
            res = align(TEST_WAV_FILE, text, model="visai-openspeech-offline", device="cpu", levels="word,char,token")
        finally:
            pythaiasr._model, pythaiasr._model_name = saved

        dur = sf.info(TEST_WAV_FILE).duration
        words = res["words"]
        self.assertEqual([w["text"] for w in words], text.split())
        self.assertTrue(all(w["aligned"] for w in words))
        self.assertTrue(all(0.0 <= w["start"] <= w["end"] <= dur + 1e-6 for w in words))
        self.assertTrue(all(a["start"] <= b["start"] for a, b in zip(words, words[1:])))
        self.assertGreater(res["score"], 0.5)
        self.assertEqual(len(res["chars"]), len(text.replace(" ", "")))


if __name__ == "__main__":
    unittest.main()
