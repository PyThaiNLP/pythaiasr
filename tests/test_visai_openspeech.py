# -*- coding: utf-8 -*-
import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from pythaiasr import (
    ASR,
    VisaiOpenSpeechOffline,
    VisaiOpenSpeechStreaming,
)
from pythaiasr.visai_openspeech import (
    VisaiDetokenizer,
    VisaiSpec,
    _ctc_collapse_runs,
    _split_long_audio,
)


def _sample_spec_dict() -> dict:
    return {
        "frontend": {"sample_rate": 16000, "hop_length": 160, "n_fft": 512, "n_mels": 80},
        "encoder": {"subsampling": 8, "d_model": 16},
        "decoder": {"n_layers": 2, "max_prompt_pos": 64, "max_text_pos": 512},
        "vocab": {
            "blank": 0,
            "pad": 1,
            "eot": 3,
            "text0": 888,
            "ids": {
                "<|sot|>": 2,
                "<|eot|>": 3,
                "<|th|>": 18,
                "<|transcribe|>": 12,
                "<|itn|>": 13,
                "<|noitn|>": 14,
                "<|pnc|>": 15,
                "<|nopnc|>": 16,
                "<|timestamps|>": 6,
                "<|notimestamps|>": 7,
                "<|nospeakerchange|>": 9,
                "<|t0|>": 512,
            },
        },
        "stream_dec": {"format": "in", "wait_id": 37, "lookaheads": [4]},
    }


class TestVisaiOpenSpeechHelpers(unittest.TestCase):
    def test_spec_prompt(self):
        spec = VisaiSpec(_sample_spec_dict())
        self.assertAlmostEqual(spec.frames_per_second, 12.5)
        prompt = spec.prompt(lang="th", itn=True, pnc=True, timestamps=False)
        self.assertEqual(prompt, [2, 18, 12, 13, 15, 7, 9])

        prompt_auto = spec.prompt(lang=None, itn=False, pnc=False, timestamps=True)
        self.assertEqual(prompt_auto, [2, 12, 14, 16, 6, 9])

    def test_ctc_collapse_runs(self):
        seq = np.array([0, 900, 900, 0, 901, 901, 902, 0], dtype=np.int64)
        runs = _ctc_collapse_runs(seq, blank=0)
        self.assertEqual(runs, [(900, 1, 3), (901, 4, 6), (902, 6, 7)])

    def test_split_long_audio(self):
        short = np.zeros(16000 * 5, dtype=np.float32)
        wins = _split_long_audio(short, sr=16000, max_seconds=30.0)
        self.assertEqual(len(wins), 1)
        self.assertEqual(wins[0][0], 0)
        self.assertEqual(len(wins[0][1]), len(short))

        long_audio = np.zeros(16000 * 45, dtype=np.float32)
        wins_long = _split_long_audio(long_audio, sr=16000, max_seconds=30.0, min_seconds=20.0)
        self.assertGreaterEqual(len(wins_long), 2)
        self.assertEqual(sum(len(seg) for _, seg in wins_long), len(long_audio))


class TestVisaiOpenSpeechRouting(unittest.TestCase):
    @patch("pythaiasr.VisaiOpenSpeechOffline")
    def test_asr_routes_offline_precisions(self, mock_offline):
        for model_name, expected_prec, expected_mode in [
            ("visai_openspeech_offline_fp32", "fp32", "decoder"),
            ("visai_openspeech_offline_int8", "int8", "decoder"),
            ("visai_openspeech_offline_int4", "int4", "decoder"),
            ("visai_openspeech_offline_ctc_int4", "int4", "ctc"),
            ("VISAI-AI/visai-openspeech-offline-flash-preview", "fp32", "decoder"),
        ]:
            mock_offline.reset_mock()
            asr_obj = ASR(model=model_name, device="cpu")
            self.assertTrue(asr_obj.is_visai_offline)
            mock_offline.assert_called_once_with(device="cpu", precision=expected_prec, mode=expected_mode)

    @patch("pythaiasr.VisaiOpenSpeechStreaming")
    def test_asr_routes_streaming_precisions(self, mock_streaming):
        for model_name, expected_prec in [
            ("visai_openspeech_streaming_fp32", "fp32"),
            ("visai_openspeech_streaming_int8", "int8"),
            ("visai_openspeech_streaming_int4", "int4"),
            ("VISAI-AI/visai-openspeech-streaming-flash-preview", "fp32"),
        ]:
            mock_streaming.reset_mock()
            asr_obj = ASR(model=model_name, device="cpu")
            self.assertTrue(asr_obj.is_visai_streaming)
            mock_streaming.assert_called_once_with(device="cpu", precision=expected_prec)


class TestVisaiOpenSpeechOfflineMocked(unittest.TestCase):
    def test_offline_ctc_transcribe(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            spec_path = os.path.join(tmpdir, "spec.json")
            with open(spec_path, "w", encoding="utf-8") as f:
                json.dump(_sample_spec_dict(), f)
            tok_path = os.path.join(tmpdir, "tokenizer.model")
            open(tok_path, "wb").close()
            enc_path = os.path.join(tmpdir, "encoder5_ctc.int4.onnx")
            open(enc_path, "wb").close()

            fake_sess = MagicMock()
            out_enc_lens = MagicMock()
            out_enc_lens.name = "enc_lens"
            out_ctc_ids = MagicMock()
            out_ctc_ids.name = "ctc_ids"
            fake_sess.get_outputs.return_value = [out_enc_lens, out_ctc_ids]
            fake_sess.run.return_value = [
                np.array([4], dtype=np.int64),
                np.array([[0, 900, 900, 0]], dtype=np.int64),
            ]

            with patch("pythaiasr.visai_openspeech._make_ort_session", return_value=fake_sess), patch.object(
                VisaiDetokenizer, "decode", return_value="สวัสดี"
            ):
                engine = VisaiOpenSpeechOffline(model_dir=tmpdir, precision="int4", mode="ctc", device="cpu")
                audio = np.zeros(16000, dtype=np.float32)
                self.assertEqual(engine.transcribe(audio), "สวัสดี")
                res = engine.transcribe(audio, return_timestamps=True)
                self.assertEqual(res["text"], "สวัสดี")
                self.assertEqual(len(res["chunks"]), 1)


if __name__ == "__main__":
    unittest.main()
