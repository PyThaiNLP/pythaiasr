# -*- coding: utf-8 -*-
import os
import unittest
from unittest.mock import patch

import numpy as np

from pythaiasr import ASR, PruksaASR, PruksaStreamingASR, asr
from pythaiasr.download import (
    DEFAULT_PRUKSA_OFFLINE_URLS_INT8,
    DEFAULT_PRUKSA_STREAM_URLS_INT8,
)
from pythaiasr.pruksa import (
    extract_pruksa_features,
    pad_streaming_clip_for_flush,
    split_audio_at_pauses,
)

TEST_WAV = os.path.join(os.path.dirname(__file__), "test.wav")


class TestPruksaASRUnit(unittest.TestCase):
    def test_extract_pruksa_features_offline_and_stream(self):
        wav = np.random.default_rng(0).normal(0.0, 0.05, 16000).astype(np.float32)

        feat_off, n_off = extract_pruksa_features(wav, sample_rate=16000, n_mels=80, normalize="per_feature")
        self.assertEqual(feat_off.ndim, 3)
        self.assertEqual(feat_off.shape[0], 1)
        self.assertEqual(feat_off.shape[1], 80)
        self.assertEqual(feat_off.shape[2], n_off)
        self.assertEqual(feat_off.dtype, np.float32)

        feat_str, n_str = extract_pruksa_features(wav, sample_rate=16000, n_mels=128, normalize="NA")
        self.assertEqual(feat_str.shape, (1, 128, n_str))
        self.assertEqual(feat_str.dtype, np.float32)

    def test_pad_streaming_clip_for_flush(self):
        short_wav = np.ones(8000, dtype=np.float32)  # 0.5s (<1.2s -> lead 0.16s + tail 0.64s)
        padded = pad_streaming_clip_for_flush(short_wav, sr=16000)
        self.assertEqual(padded.size, 8000 + 2560 + 10240)

        long_wav = np.ones(32000, dtype=np.float32)  # 2.0s (>=1.2s -> tail 0.64s only)
        padded_long = pad_streaming_clip_for_flush(long_wav, sr=16000)
        self.assertEqual(padded_long.size, 32000 + 10240)

    def test_split_audio_at_pauses(self):
        short_wav = np.zeros(16000 * 5, dtype=np.float32)
        chunks = split_audio_at_pauses(short_wav, sr=16000)
        self.assertEqual(len(chunks), 1)

        long_wav = np.random.default_rng(1).normal(0.0, 0.05, 16000 * 40).astype(np.float32)
        long_wav[16000 * 20 : 16000 * 21] = 0.0  # 1s pause at 20s
        long_chunks = split_audio_at_pauses(long_wav, sr=16000, max_sec=27.0, min_sec=14.0)
        self.assertGreaterEqual(len(long_chunks), 2)

    def test_download_urls(self):
        self.assertIn("geniustree/pruksa/resolve/main/onnx_int8/encoder_int8.onnx", DEFAULT_PRUKSA_OFFLINE_URLS_INT8["encoder"])
        self.assertIn("geniustree/pruksa/resolve/main/onnx_int8/decoder_joint_int8.onnx", DEFAULT_PRUKSA_OFFLINE_URLS_INT8["decoder_joint"])
        self.assertIn("geniustree/pruksa-stream/resolve/main/onnx_int8/encoder_int8.onnx", DEFAULT_PRUKSA_STREAM_URLS_INT8["encoder"])
        self.assertIn("geniustree/pruksa-stream/resolve/main/onnx_int8/tokens.txt", DEFAULT_PRUKSA_STREAM_URLS_INT8["tokens"])

    @patch("pythaiasr.PruksaASR")
    def test_asr_routing(self, mock_cls):
        ASR(model="pruksa", device="cpu")
        mock_cls.assert_called_with(streaming=False, device="cpu")

        ASR(model="geniustree/pruksa", device="cpu")
        mock_cls.assert_called_with(streaming=False, device="cpu")

        ASR(model="pruksa_stream", device="cpu")
        mock_cls.assert_called_with(streaming=True, device="cpu")

        ASR(model="geniustree/pruksa-stream", device="cpu")
        mock_cls.assert_called_with(streaming=True, device="cpu")


class TestPruksaASRIntegration(unittest.TestCase):
    def test_end_to_end_offline_and_timestamps(self):
        res = asr(TEST_WAV, model="pruksa", device="cpu", return_timestamps=True)
        self.assertIsInstance(res, dict)
        self.assertIn("ทดสอบ", res["text"])
        self.assertGreater(len(res["chunks"]), 0)

    def test_end_to_end_streaming_and_session(self):
        from pythaiasr.typhoon import load_audio

        eng = PruksaStreamingASR(device="cpu")
        text = eng.transcribe(TEST_WAV)
        self.assertIsInstance(text, str)
        self.assertIn("ทดสอบ", text)

        wav = load_audio(TEST_WAV, target_sr=16000)
        st = eng.stream(sample_rate=16000, step_sec=0.56)
        step = int(0.56 * 16000)
        parts = []
        for i in range(0, len(wav), step):
            out = st.process_chunk(wav[i : i + step])
            if out:
                parts.append(out)
        tail = st.flush()
        if tail:
            parts.append(tail)
        joined = " ".join(parts)
        self.assertIn("ทดสอบ", joined)


if __name__ == "__main__":
    unittest.main()
