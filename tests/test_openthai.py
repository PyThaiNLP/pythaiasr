# -*- coding: utf-8 -*-
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pythaiasr import ASR, OpenThaiASREdge, asr
from pythaiasr.download import (
    DEFAULT_OPENTHAI_ASR_EDGE_URLS,
    get_openthai_asr_edge_model_files,
)
from pythaiasr.pruksa import split_audio_at_pauses
from pythaiasr.typhoon import load_audio
from pythaiasr.typhoon_edge import TyphoonASREdge

try:
    import torch
except ImportError:
    torch = None

TEST_WAV = os.path.join(os.path.dirname(__file__), "test.wav")
OFFLINE_ID = "iapp/OpenThai2.1-ASR-Offline-20261212"


class TestOpenThaiASRUnit(unittest.TestCase):
    def test_download_urls(self):
        base = "https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205/resolve/main/onnx/"
        expected = {
            "encoder": "encoder.onnx",
            "decoder_joint": "decoder_joint.onnx",
            "ctc": "ctc.onnx",
            "tokenizer": "tokenizer.model",
            "meta": "meta.json",
        }
        for key, fname in expected.items():
            self.assertEqual(DEFAULT_OPENTHAI_ASR_EDGE_URLS[key], base + fname)

    def test_model_files_fetch_only_the_head_in_use(self):
        with tempfile.TemporaryDirectory() as d, patch("pythaiasr.download.download_file") as dl:
            get_openthai_asr_edge_model_files(decoder="ctc", model_dir=d)
            fetched = sorted(os.path.basename(c.args[1]) for c in dl.call_args_list)
            self.assertEqual(fetched, ["ctc.onnx", "meta.json", "tokenizer.model"])

            dl.reset_mock()
            get_openthai_asr_edge_model_files(decoder="tdt", model_dir=d)
            fetched = sorted(os.path.basename(c.args[1]) for c in dl.call_args_list)
            self.assertEqual(fetched, ["decoder_joint.onnx", "encoder.onnx", "meta.json", "tokenizer.model"])

            with self.assertRaises(ValueError):
                get_openthai_asr_edge_model_files(decoder="beam", model_dir=d)

    @patch("pythaiasr.OpenThaiASREdge")
    def test_asr_routing_edge(self, mock_cls):
        for name in ("openthai_asr_edge", "openthai-asr-edge", "iapp/OpenThai2.1-ASR-Edge-20261205"):
            ASR(model=name, device="cpu")
            mock_cls.assert_called_with(decoder="tdt", device="cpu")
        for name in ("openthai_asr_edge_ctc", "openthai-asr-edge-ctc"):
            ASR(model=name, device="cpu")
            mock_cls.assert_called_with(decoder="ctc", device="cpu")

    def test_long_audio_is_cut_at_pauses_and_times_shifted(self):
        sr = 16000
        rng = np.random.default_rng(0)
        parts = []
        for _ in range(4):
            parts += [rng.normal(0.0, 0.1, 10 * sr).astype(np.float32), np.zeros(sr, dtype=np.float32)]
        audio = np.concatenate(parts)
        pieces = split_audio_at_pauses(audio, sr=sr, max_sec=20.0, min_sec=12.0)
        self.assertGreaterEqual(len(pieces), 2)

        def fake_transcribe(self_, seg, sampling_rate=None, return_timestamps=None, **kwargs):
            chunk = {"text": "ก", "timestamp": (0.5, 0.6), "start": 0.5, "end": 0.6}
            return {"text": "ก", "chunks": [chunk], "timestamps": [chunk], "duration": len(seg) / sr}

        eng = OpenThaiASREdge.__new__(OpenThaiASREdge)  # no model files needed
        eng.sample_rate = sr
        eng.max_piece_sec = 20.0
        with patch.object(TyphoonASREdge, "transcribe", fake_transcribe):
            res = eng.transcribe(audio, sampling_rate=sr, return_timestamps=True)
            text = eng.transcribe(audio, sampling_rate=sr)

        self.assertEqual(text, " ".join(["ก"] * len(pieces)))
        self.assertEqual(res["text"], text)
        self.assertEqual(res["duration"], round(len(audio) / sr, 3))
        # every piece after the first starts with 0.1 s of added silence
        expected = [round(start + 0.5 - (0.1 if i else 0.0), 3) for i, (start, _, _) in enumerate(pieces)]
        self.assertEqual([c["start"] for c in res["chunks"]], expected)

    def test_offline_without_torch(self):
        if torch is not None:
            self.skipTest("torch is installed")
        for name in ("openthai_asr_offline", OFFLINE_ID):
            with self.assertRaises(ImportError) as ctx:
                ASR(model=name)
            self.assertIn("pip install pythaiasr[torch]", str(ctx.exception))

    @unittest.skipIf(torch is None, "torch not installed")
    def test_offline_loads_hf_id_and_asks_for_thai(self):
        with patch("transformers.WhisperProcessor.from_pretrained") as proc_fp, patch(
            "transformers.WhisperForConditionalGeneration.from_pretrained"
        ) as model_fp:
            proc = proc_fp.return_value
            proc.return_value.input_features = torch.zeros(1, 128, 3000)
            proc.batch_decode.return_value = ["สวัสดี"]
            model = model_fp.return_value.to.return_value
            model.generate.return_value = torch.tensor([[1, 2]])

            obj = ASR(model="openthai_asr_offline", device="cpu")
            proc_fp.assert_called_with(OFFLINE_ID)
            model_fp.assert_called_with(OFFLINE_ID)
            self.assertEqual(obj(np.zeros(16000, dtype=np.float32)), "สวัสดี")
            self.assertEqual(model.generate.call_args.kwargs, {"language": "th", "task": "transcribe"})

            # other Whisper models keep their own generation settings
            model.generate.reset_mock()
            other = ASR(model="biodatlab/whisper-small-th-combined", device="cpu")
            other(np.zeros(16000, dtype=np.float32))
            self.assertEqual(model.generate.call_args.kwargs, {})


def _skip_if_download_failed(test: unittest.TestCase, exc: RuntimeError) -> None:
    if "Failed to download" in str(exc):
        test.skipTest(f"OpenThai2.1 ASR Edge download not possible in current environment: {exc}")
    raise exc


class TestOpenThaiASREdgeIntegration(unittest.TestCase):
    def test_end_to_end_tdt_and_timestamps(self):
        try:
            text = asr(TEST_WAV, model="openthai_asr_edge", device="cpu")
        except RuntimeError as exc:
            _skip_if_download_failed(self, exc)
        self.assertIsInstance(text, str)
        self.assertIn("ทดสอบ", text)

        res = asr(TEST_WAV, model="openthai_asr_edge", device="cpu", return_timestamps=True)
        self.assertEqual(res["text"], text)
        self.assertGreater(len(res["chunks"]), 0)
        self.assertLessEqual(res["chunks"][-1]["end"], res["duration"] + 0.08)

    def test_end_to_end_ctc_array(self):
        wav = load_audio(TEST_WAV, target_sr=16000)
        try:
            text = asr(wav, model="openthai_asr_edge_ctc", device="cpu", sampling_rate=16000)
        except RuntimeError as exc:
            _skip_if_download_failed(self, exc)
        self.assertIn("ทดสอบ", text)


class TestOpenThaiASROfflineIntegration(unittest.TestCase):
    @unittest.skipIf(torch is None, "torch not installed")
    def test_end_to_end_offline(self):
        wav = load_audio(TEST_WAV, target_sr=16000)
        text = asr(wav, model="openthai_asr_offline", device="cpu", sampling_rate=16000)
        self.assertIn("ทดสอบ", text)


if __name__ == "__main__":
    unittest.main()
