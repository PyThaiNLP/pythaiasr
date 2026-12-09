# -*- coding: utf-8 -*-
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import hashlib

import numpy as np

import pythaiasr
from pythaiasr import AlignError, VisaiOpenSpeechOffline, align, get_pythaiasr_path
from pythaiasr import visai_align as al
from pythaiasr import visai_window
from pythaiasr.download import VISAI_CTC_IDS_SHA256, download_file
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


class TestWindowParity(unittest.TestCase):
    """visai_window is the inference server's long-form windower; the expected cuts below were computed with the
    server's own speech_server.audio.windows on the same signals."""

    @staticmethod
    def _signal(spec):
        parts = []
        for sec, loud in spec:
            n = int(round(sec * 16000))
            t = np.arange(n) / 16000
            if loud:
                env = 0.6 + 0.4 * np.sin(2 * np.pi * 3 * t)
                parts.append((0.3 * env * np.sin(2 * np.pi * 220 * t)).astype(np.float32))
            else:
                parts.append(np.zeros(n, np.float32))
        return np.concatenate(parts)

    def test_tail_recut(self):
        # 31.2 s: the first cut falls in the trailing silence (about 28 s), the 3 s tail does not fit with the
        # previous window, so the two are re-cut near their middle (15.65 s), as the server does
        x = self._signal([(5, 1), (0.3, 0), (5, 1), (0.3, 0), (5, 1), (0.3, 0), (5, 1), (0.3, 0), (4, 1), (6, 0)])
        self.assertEqual(visai_window.windows(x, 30.0, 20.0), [(0, 250400), (250400, 499200)])
        w = visai_window.Windower(30.0, 20.0)
        list(w.feed(x))
        list(w.flush())
        self.assertEqual(w.stats["tail_recut"], 1)

    def test_multi_window(self):
        spec = [(12, 1), (0.8, 0)] * 5 + [(10.8, 1)]
        x = self._signal(spec)
        self.assertEqual(visai_window.windows(x, 30.0, 20.0), [(0, 403040), (403040, 812640), (812640, 1196800)])
        x2 = self._signal([(20.5, 1), (1, 0), (25, 1), (1, 0), (2.5, 1)])
        self.assertEqual(visai_window.windows(x2, 30.0, 20.0), [(0, 335840), (335840, 800000)])

    def test_short_and_empty(self):
        self.assertEqual(visai_window.windows(np.zeros(16000, np.float32)), [(0, 16000)])
        self.assertEqual(visai_window.windows(np.zeros(0, np.float32)), [])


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


def _sp_stub():
    stub = MagicMock()
    stub._sp = _SPWithIds()
    stub.vocab_size = stub._sp.get_piece_size()
    stub.id_to_piece.side_effect = stub._sp.id_to_piece
    return stub


def _session(rows=4):
    """A mock ONNX session whose first output has `rows` columns (what _check_ctc_head reads)."""
    sess = MagicMock()
    out = MagicMock()
    out.shape = ["B", "T", rows]
    sess.get_outputs.return_value = [out]
    return sess


class _MockedEngineCase(unittest.TestCase):
    """A temp model folder with spec.json and an empty tokenizer (the SentencePiece is stubbed); the dependency check
    is patched so these tests run without sentencepiece / protobuf installed."""

    files = ("spec.json", "tokenizer.model")

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        with open(os.path.join(self._tmp.name, "spec.json"), "w", encoding="utf-8") as f:
            json.dump(_engine_spec(), f)
        for name in self.files:
            if name != "spec.json":
                open(os.path.join(self._tmp.name, name), "wb").close()
        self._deps = patch("pythaiasr.visai_openspeech._require_align_deps")
        self._deps.start()

    def tearDown(self):
        self._deps.stop()
        self._tmp.cleanup()

    def _build(self, mode="align", precision="int4"):
        with patch("pythaiasr.visai_openspeech._make_ort_session", side_effect=lambda *a, **k: _session()), patch(
            "pythaiasr.visai_openspeech.SentencePieceDecoder", return_value=_sp_stub()
        ):
            return VisaiOpenSpeechOffline(model_dir=self._tmp.name, precision=precision, mode=mode, device="cpu")


class TestEngineAlignMocked(_MockedEngineCase):
    def _engine(self, path):
        """An align-only engine whose encoder gives one frame per 80 ms of audio and whose CTC head follows `path`
        (indexed by absolute frame: the audio's sample values carry the frame index)."""
        eng = self._build()
        lp_full = _lp(path, 4)

        def enc_run(names, feeds):
            audio = feeds["audio"][0]
            n = int(feeds["audio_lens"][0]) // 1280
            enc = np.zeros((1, n, 4), np.float32)
            enc[0, :, 0] = np.rint(audio[np.arange(n) * 1280] * 1e4)
            return [enc, np.array([n], np.int64)]

        eng.enc_sess = MagicMock()
        eng.enc_sess.run.side_effect = enc_run
        eng.ctc_lp_sess = MagicMock()
        eng.ctc_lp_sess.run.side_effect = lambda names, feeds: [lp_full[feeds["enc"][0, :, 0].astype(int)][None]]
        return eng

    @staticmethod
    def _audio(n_frames):
        """Audio whose value at each sample is its frame index / 1e4 (a slow ramp the mocked encoder decodes)."""
        return ((np.arange(n_frames * 1280) // 1280) / 1e4).astype(np.float32)

    def test_align_known_path(self):
        # 8 frames (0.64 s): blank, hello, hello, blank, blank, world, blank, blank
        eng = self._engine([0, 1, 1, 0, 0, 2, 0, 0])
        res = eng.align(self._audio(8), "hello world", levels="word,char,token")
        self.assertTrue(res["ok"])
        self.assertEqual(res["windows"], 1)
        self.assertEqual(res["tokens_aligned"], 2)
        self.assertEqual([(w["text"], w["start"], w["end"]) for w in res["words"]],
                         [("hello", 0.08, 0.4), ("world", 0.4, 0.64)])
        self.assertEqual([t["text"] for t in res["tokens"]], [" hello", " world"])
        self.assertAlmostEqual(res["score"], 0.9, places=3)
        self.assertEqual(len(res["chars"]), 10)

    def test_align_two_windows(self):
        # 500 frames (40 s) cut into two windows; "hello" at frame 5, "world" at frame 450 (in the second window)
        path = [0] * 500
        path[5], path[450] = 1, 2
        eng = self._engine(path)
        x = self._audio(500)
        cuts = visai_window.windows(x, 30.0, 20.0)
        self.assertEqual(len(cuts), 2)
        res = eng.align(x, "hello world", levels=("word", "token"))
        self.assertEqual(res["windows"], 2)
        hello, world = res["words"]
        self.assertAlmostEqual(hello["start"], 0.4, places=2)
        self.assertLess(abs(world["start"] - 36.0), 0.1)  # frame 450 x 80 ms, within a frame of the window offset
        self.assertLessEqual(hello["end"], world["start"])

    def test_align_punctuation_on_and_off(self):
        eng = self._engine([0, 1, 1, 0, 0, 2, 0, 0])
        audio = self._audio(8)
        res = eng.align(audio, "hello, world!")
        marks = [c for c in res["chars"] if c["char"] in ",!"]
        self.assertEqual(len(marks), 2)
        self.assertTrue(all(not c["aligned"] and c["start"] == c["end"] for c in marks))
        self.assertEqual([w["text"] for w in res["words"]], ["hello,", "world!"])
        self.assertEqual(res["tokens_unaligned"], 0)  # punctuation is stripped before tokenization
        # punct=True: "," and "!" are byte tokens with no CTC row in this vocabulary, so they stay unaligned
        res_p = eng.align(audio, "hello, world!", punct=True, levels=("token",))
        self.assertEqual((res_p["tokens_aligned"], res_p["tokens_unaligned"]), (2, 2))
        self.assertEqual(set(res_p), {"ok", "frame_seconds", "windows", "score", "tokens_aligned",
                                      "tokens_unaligned", "tokens"})

    def test_align_errors(self):
        eng = self._engine([0, 1, 0, 2, 0])
        audio = self._audio(5)
        with self.assertRaises(AlignError):
            eng.align(audio, "   ")
        with self.assertRaises(AlignError):
            eng.align(audio, "?!")
        with self.assertRaisesRegex(AlignError, "audio is empty"):
            eng.align(np.zeros(0, np.float32), "hello")
        with self.assertRaisesRegex(AlignError, "needs at least"):
            # 9 tokens need 9 frames; the audio has 5 (impossible alignment)
            eng.align(audio, " ".join(["hello world again"] * 3))
        eng.align_max_mb = 1e-6
        with self.assertRaisesRegex(AlignError, "too long to align"):
            eng.align(audio, "hello world")


class TestAlignNoDownloadOnError(_MockedEngineCase):
    """Every error found by the cheap checks is raised before any graph is loaded or downloaded."""

    def test_engine_errors_never_load_or_download(self):
        eng = self._build()  # align mode: spec + tokenizer only
        self.assertIsNone(eng.enc_sess)
        self.assertIsNone(eng.ctc_lp_sess)
        audio = np.zeros(5 * 1280, np.float32)
        with patch("pythaiasr.download.download_file") as dl, patch(
            "pythaiasr.visai_openspeech._make_ort_session"
        ) as mk:
            for text in ("", "?!", " ".join(["hello world again"] * 3)):
                with self.assertRaises(AlignError):
                    eng.align(audio, text)
            with self.assertRaises(AlignError):
                eng.align(np.zeros(0, np.float32), "hello")
            eng.align_max_mb = 1e-6
            with self.assertRaisesRegex(AlignError, "too long"):
                eng.align(audio, "hello world")
            dl.assert_not_called()
            mk.assert_not_called()
        self.assertIsNone(eng.enc_sess)
        self.assertIsNone(eng.ctc_lp_sess)

    def test_top_level_errors_never_construct_or_download(self):
        with patch("pythaiasr.download.download_file") as dl, patch("pythaiasr.VisaiOpenSpeechOffline") as ctor:
            with self.assertRaises(AlignError):
                align(np.zeros(16000, np.float32), "  ")
            with self.assertRaisesRegex(AlignError, "only punctuation"):
                align(np.zeros(16000, np.float32), "?! ...")
            with self.assertRaises(AlignError):
                align(np.zeros(0, np.float32), "สวัสดี")
            with self.assertRaises(ValueError):
                align(np.zeros(16000, np.float32), "สวัสดี", model="visai_openspeech_streaming")
            dl.assert_not_called()
            ctor.assert_not_called()


class TestAlignDependencies(unittest.TestCase):
    def test_missing_sentencepiece_or_protobuf(self):
        from pythaiasr.visai_openspeech import _require_align_deps

        for mod in ("sentencepiece", "google.protobuf"):
            with patch.dict(sys.modules, {mod: None}), patch("pythaiasr.download.download_file") as dl, patch(
                "pythaiasr.VisaiOpenSpeechOffline"
            ) as ctor:
                with self.assertRaisesRegex(ImportError, r"pythaiasr\[align\]"):
                    _require_align_deps()
                with self.assertRaisesRegex(ImportError, r"pythaiasr\[align\]"):
                    align(np.zeros(16000, np.float32), "สวัสดี")
                dl.assert_not_called()
                ctor.assert_not_called()


_MOCK_IDS_SHA256 = hashlib.sha256(b"0,900,901,902").hexdigest()  # digest of the mocked spec's ctc_ids


class TestInitAlign(_MockedEngineCase):
    files = ("spec.json", "tokenizer.model", "encoder5_ctc.int4.onnx", "encoder5.int4.onnx", "cross_kv3.int4.onnx",
             "dec_prefill_argmax.int4.onnx", "dec_lean_argmax.int4.onnx")

    def _init(self, eng, rows=4, ids_sha256=_MOCK_IDS_SHA256):
        """_init_align with the file lookup and sessions mocked; the CTC file check is patched to pass and the pinned
        vocabulary digest set to the mocked spec's (unless given)."""
        made = []

        def fake_files(model_dir=None, precision="fp32", urls=None, keys=()):
            return {k: os.path.join(model_dir, f"{k}.onnx") for k in keys}

        def fake_session(path, **kw):
            made.append(os.path.basename(path))
            return _session(rows)

        with patch("pythaiasr.visai_openspeech.get_visai_openspeech_align_model_files", side_effect=fake_files) as gf, \
                patch("pythaiasr.visai_openspeech._make_ort_session", side_effect=fake_session), \
                patch("pythaiasr.visai_openspeech._verify_ctc_file"), \
                patch("pythaiasr.visai_openspeech.VISAI_CTC_IDS_SHA256", ids_sha256):
            eng._init_align()
        return gf, made

    def test_decoder_mode_reuses_its_encoder(self):
        eng = self._build(mode="decoder")
        enc = eng.enc_sess
        gf, made = self._init(eng)
        self.assertEqual(gf.call_args.kwargs["keys"], ("ctc_lp",))
        self.assertEqual(made, ["ctc_lp.onnx"])
        self.assertIs(eng.enc_sess, enc)

    def test_ctc_mode_loads_the_full_encoder_not_the_ctc_only_one(self):
        eng = self._build(mode="ctc")
        ctc_only = eng.enc_ctc_sess
        self.assertIsNone(eng.enc_sess)
        gf, made = self._init(eng)
        self.assertEqual(gf.call_args.kwargs["keys"], ("encoder", "ctc_lp"))
        self.assertEqual(sorted(made), ["ctc_lp.onnx", "encoder.onnx"])
        self.assertIs(eng.enc_ctc_sess, ctc_only)
        self.assertIsNotNone(eng.enc_sess)

    def test_align_mode_loads_only_encoder_and_ctc_head(self):
        with patch("pythaiasr.visai_openspeech._make_ort_session") as mk, patch(
            "pythaiasr.visai_openspeech.SentencePieceDecoder", return_value=_sp_stub()
        ):
            eng = VisaiOpenSpeechOffline(model_dir=self._tmp.name, precision="int4", mode="align", device="cpu")
            mk.assert_not_called()
        self.assertTrue(all(x is None for x in (eng.enc_sess, eng.enc_ctc_sess, eng.cross_sess, eng.prefill_sess,
                                                 eng.step_sess)))
        with self.assertRaises(ValueError):
            eng.transcribe(np.zeros(16000, np.float32))
        _, made = self._init(eng)
        self.assertEqual(sorted(made), ["ctc_lp.onnx", "encoder.onnx"])

    def test_ctc_head_rows_must_match_spec(self):
        eng = self._build()
        with self.assertRaisesRegex(RuntimeError, "different model versions"):
            self._init(eng, rows=5)
        self.assertIsNone(eng.ctc_lp_sess)

    def test_pinned_head_needs_the_pinned_vocabulary(self):
        eng = self._build()
        with self.assertRaisesRegex(RuntimeError, "pinned CTC head"):
            self._init(eng, ids_sha256=VISAI_CTC_IDS_SHA256)  # the real pinned digest: the mocked ids differ
        self.assertIsNone(eng.ctc_lp_sess)

    def test_wrong_ctc_file_is_refused_before_any_session(self):
        eng = self._build()
        bad = os.path.join(self._tmp.name, "ctc_lp.fp32.onnx")
        with open(bad, "wb") as f:
            f.write(b"not the pinned head")
        with patch("pythaiasr.visai_openspeech.get_visai_openspeech_align_model_files",
                   return_value={"encoder": os.path.join(self._tmp.name, "encoder.onnx"), "ctc_lp": bad}), \
                patch("pythaiasr.visai_openspeech._make_ort_session") as mk:
            with self.assertRaisesRegex(RuntimeError, "not the pinned CTC head"):
                eng._init_align()
            mk.assert_not_called()
        self.assertIsNone(eng.ctc_lp_sess)
        self.assertIsNone(eng.enc_sess)

    def test_concurrent_first_calls_load_once(self):
        eng = self._build()
        made, lock = [], threading.Lock()

        def slow_session(path, **kw):
            time.sleep(0.05)
            with lock:
                made.append(os.path.basename(path))
            return _session()

        def fake_files(model_dir=None, precision="fp32", urls=None, keys=()):
            return {k: os.path.join(model_dir, f"{k}.onnx") for k in keys}

        with patch("pythaiasr.visai_openspeech.get_visai_openspeech_align_model_files", side_effect=fake_files), \
                patch("pythaiasr.visai_openspeech._make_ort_session", side_effect=slow_session), \
                patch("pythaiasr.visai_openspeech._verify_ctc_file"), \
                patch("pythaiasr.visai_openspeech.VISAI_CTC_IDS_SHA256", _MOCK_IDS_SHA256):
            threads = [threading.Thread(target=eng._init_align) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.assertEqual(sorted(made), ["ctc_lp.onnx", "encoder.onnx"])


class TestCtcHeadProvenance(unittest.TestCase):
    """get_visai_openspeech_align_model_files hashes the CTC head every time, existing destination included."""

    GOOD, BAD = b"pinned ctc head bytes", b"some other onnx file"

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dest = os.path.join(self._tmp.name, "ctc_lp.fp32.onnx")
        self._pin = patch("pythaiasr.download.VISAI_CTC_LP_SHA256", hashlib.sha256(self.GOOD).hexdigest())
        self._pin.start()

    def tearDown(self):
        self._pin.stop()
        self._tmp.cleanup()

    def _get(self, payload):
        def fake_download(url, dest):
            with open(dest, "wb") as f:
                f.write(payload)
            return dest

        with patch("pythaiasr.download.download_file", side_effect=fake_download) as dl:
            try:
                return pythaiasr.download.get_visai_openspeech_align_model_files(
                    model_dir=self._tmp.name, keys=("ctc_lp",)), dl
            finally:
                self.dl = dl

    def _read(self):
        with open(self.dest, "rb") as f:
            return f.read()

    def _leftovers(self):
        return [n for n in os.listdir(self._tmp.name) if n != "ctc_lp.fp32.onnx"]

    def test_existing_wrong_file_is_replaced_from_a_verified_download(self):
        with open(self.dest, "wb") as f:
            f.write(self.BAD)
        paths, dl = self._get(self.GOOD)
        self.assertEqual(paths["ctc_lp"], self.dest)
        self.assertEqual(self._read(), self.GOOD)
        self.assertEqual(dl.call_count, 1)
        self.assertEqual(self._leftovers(), [])

    def test_existing_wrong_file_and_wrong_download_raise_and_install_nothing(self):
        with open(self.dest, "wb") as f:
            f.write(self.BAD)
        with self.assertRaisesRegex(RuntimeError, "does not match the pinned CTC head"):
            self._get(self.BAD + b"!")
        self.assertEqual(self._read(), self.BAD)  # untouched; _init_align refuses it before loading
        self.assertEqual(self._leftovers(), [])

    def test_local_candidates_verified_before_install(self):
        with tempfile.TemporaryDirectory() as c1, tempfile.TemporaryDirectory() as c2:
            bad, good = os.path.join(c1, "ctc_lp.fp32.onnx"), os.path.join(c2, "ctc_lp.fp32.onnx")
            for path, data in ((bad, self.BAD), (good, self.GOOD)):
                with open(path, "wb") as f:
                    f.write(data)
            with open(self.dest, "wb") as f:
                f.write(self.BAD)
            with patch("pythaiasr.download.download_file") as dl:
                out = pythaiasr.download._ensure_ctc_lp(self.dest, "http://example.invalid/x", [bad, good])
            dl.assert_not_called()
        self.assertEqual(out, self.dest)
        self.assertEqual(self._read(), self.GOOD)
        self.assertEqual(self._leftovers(), [])

    def test_existing_verified_file_is_kept_without_download(self):
        with open(self.dest, "wb") as f:
            f.write(self.GOOD)
        paths, dl = self._get(self.BAD)
        self.assertEqual(self._read(), self.GOOD)
        dl.assert_not_called()


class TestAlignCacheConcurrency(unittest.TestCase):
    def test_one_engine_per_model_and_device_separate_from_asr(self):
        built, lock = [], threading.Lock()

        class FakeEngine:
            def __init__(self, device, precision, mode):
                time.sleep(0.05)
                with lock:
                    built.append((device, precision, mode))
                self.key = (device, precision)

            def align(self, audio, text, **kw):
                return {"engine": self.key, "text": text}

        saved = (pythaiasr._model, pythaiasr._model_name, dict(pythaiasr._align_engines))
        pythaiasr._align_engines.clear()
        sentinel = object()
        pythaiasr._model = sentinel
        results = []
        try:
            with patch("pythaiasr.VisaiOpenSpeechOffline", FakeEngine), patch(
                "pythaiasr.visai_openspeech._require_align_deps"
            ):
                def run(model, device):
                    r = align(np.ones(1600, np.float32), "สวัสดี", model=model, device=device)
                    with lock:
                        results.append(r["engine"])

                jobs = [("visai-openspeech-offline", "cpu")] * 6 + [("visai_openspeech_offline_int8", "cpu")] * 3 + \
                    [("visai-openspeech-offline", "cuda")] * 3
                threads = [threading.Thread(target=run, args=j) for j in jobs]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
            self.assertEqual(sorted(built), [("cpu", "fp32", "align"), ("cpu", "int8", "align"),
                                             ("cuda", "fp32", "align")])
            self.assertEqual(len(results), len(jobs))
            self.assertIs(pythaiasr._model, sentinel)  # asr()'s cached model is untouched
        finally:
            pythaiasr._model, pythaiasr._model_name = saved[0], saved[1]
            pythaiasr._align_engines.clear()
            pythaiasr._align_engines.update(saved[2])

    def test_concurrent_downloads_use_separate_temp_files(self):
        payload = os.urandom(64 * 1024)
        seen, lock = [], threading.Lock()

        class Resp:
            headers = {"content-length": str(len(payload))}

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def raise_for_status(self):
                pass

            def iter_content(self, chunk_size):
                for i in range(0, len(payload), 8192):
                    time.sleep(0.002)
                    yield payload[i:i + 8192]

        fake_requests = MagicMock()
        fake_requests.get.side_effect = lambda *a, **k: Resp()
        real_open = open

        def spy_open(path, mode="r", *a, **k):
            if "w" in mode and str(path).endswith(".tmp"):
                with lock:
                    seen.append(str(path))
            return real_open(path, mode, *a, **k)

        with tempfile.TemporaryDirectory() as d, patch.dict(sys.modules, {"requests": fake_requests}), patch(
            "builtins.open", side_effect=spy_open
        ), patch("sys.stdout"):
            dest = os.path.join(d, "model.onnx")
            threads = [threading.Thread(target=download_file, args=("http://example.invalid/m", dest))
                       for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            with real_open(dest, "rb") as f:
                self.assertEqual(f.read(), payload)
            self.assertEqual(os.listdir(d), ["model.onnx"])
        self.assertEqual(len(set(seen)), 4)


class TestVisaiAlignRealModel(unittest.TestCase):
    def test_real_align_test_wav(self):
        """Align tests/test.wav with the real offline model if its files are cached; skipped otherwise."""
        try:
            import google.protobuf  # noqa: F401
            import sentencepiece  # noqa: F401
        except ImportError:
            self.skipTest("sentencepiece / protobuf not installed")
        cache_dir = os.path.join(get_pythaiasr_path(), "visai-openspeech-offline-flash-preview-onnx")
        need = ["encoder5.fp32.onnx", "ctc_lp.fp32.onnx", "spec.json", "tokenizer.model"]
        if not (os.path.exists(TEST_WAV_FILE) and all(os.path.exists(os.path.join(cache_dir, f)) for f in need)):
            self.skipTest("VISAI OpenSpeech offline model cache or test.wav not present; skipping live alignment test.")

        import soundfile as sf

        text = "และนี่ เป็นการทดสอบ เสียงภาษาไทย"
        res = align(TEST_WAV_FILE, text, model="visai-openspeech-offline", device="cpu", levels="word,char,token")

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
