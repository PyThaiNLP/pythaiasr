# -*- coding: utf-8 -*-
import os
import unittest
from unittest.mock import patch

import numpy as np

from pythaiasr import ASR, PaxaPoopeyASR, asr
from pythaiasr.download import (
    DEFAULT_PAXA_POOPEYASR_URLS_FP32,
    DEFAULT_PAXA_POOPEYASR_URLS_INT4,
    DEFAULT_PAXA_POOPEYASR_URLS_INT8,
)
from pythaiasr.paxa_poopeyasr import _build_reader_inputs, extract_mel

TEST_WAV = os.path.join(os.path.dirname(__file__), "test.wav")


class TestPaxaPoopeyASRUnit(unittest.TestCase):
    def test_extract_mel_shapes(self):
        wav = np.zeros(16000, dtype=np.float32)
        mel, n = extract_mel(wav)
        self.assertEqual(n, 100)
        self.assertEqual(mel.shape, (1, 100, 128))
        self.assertEqual(mel.dtype, np.float32)

    def test_build_reader_inputs(self):
        seg = np.array([0, 0, 1, 1, 1], dtype=np.int64)
        oh, slot_idx, rep_idx = _build_reader_inputs(seg, k=2, up=6, upmax=12)
        self.assertEqual(oh.shape, (5, 2))
        self.assertEqual(slot_idx.shape, (12,))
        self.assertEqual(rep_idx.shape, (12,))
        self.assertTrue((slot_idx[:6] == 0).all())
        self.assertTrue((slot_idx[6:] == 1).all())

    def test_download_urls(self):
        self.assertIn("frame_encoder.fp32.onnx", DEFAULT_PAXA_POOPEYASR_URLS_FP32["frame_encoder"])
        self.assertIn("frame_encoder.int8.onnx", DEFAULT_PAXA_POOPEYASR_URLS_INT8["frame_encoder"])
        self.assertIn("frame_encoder.int4.onnx", DEFAULT_PAXA_POOPEYASR_URLS_INT4["frame_encoder"])
        self.assertIn("syllable_reader.int4.onnx", DEFAULT_PAXA_POOPEYASR_URLS_INT4["syllable_reader"])

    @patch("pythaiasr.PaxaPoopeyASR")
    def test_asr_routing(self, mock_cls):
        ASR(model="paxa_poopeyasr", device="cpu")
        mock_cls.assert_called_with(device="cpu", precision="fp32")

        ASR(model="paxa_poopeyasr_int8", device="cpu")
        mock_cls.assert_called_with(device="cpu", precision="int8")

        ASR(model="paxa_poopeyasr_int4", device="cpu")
        mock_cls.assert_called_with(device="cpu", precision="int4")

        ASR(model="paxalabs/paxa-poopeyasr-50m", device="cpu")
        mock_cls.assert_called_with(device="cpu", precision="fp32")


class TestPaxaPoopeyASRIntegration(unittest.TestCase):
    def test_end_to_end_int4_download_and_transcribe(self):
        res = asr(TEST_WAV, model="paxa_poopeyasr_int4", device="cpu", return_timestamps=True)
        self.assertIsInstance(res, dict)
        self.assertIn("ทดสอบ", res["text"])
        self.assertGreater(len(res["syllables"]), 0)
        self.assertGreater(len(res["chunks"]), 0)

    def test_end_to_end_int8_streaming(self):
        eng = PaxaPoopeyASR(device="cpu", precision="int8")
        text = eng.transcribe(TEST_WAV, stream=True)
        self.assertIsInstance(text, str)
        self.assertIn("ทดสอบ", text)


if __name__ == "__main__":
    unittest.main()
