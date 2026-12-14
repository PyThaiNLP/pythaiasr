# -*- coding: utf-8 -*-
from __future__ import annotations
import os
import sys
import logging
import threading
from typing import Optional, Union

try:
    import numpy as np
except ImportError:
    np = None

try:
    import torch
    import torchaudio
except ImportError:
    torch = None
    torchaudio = None

try:
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity(40)
except ImportError:
    pass

from pythaiasr.download import (
    get_pythaiasr_path,
    get_typhoon_model_files,
    get_diarization_model_files,
    get_nemotron_diarization_model_files,
    get_nemotron_asr_model_files,
    get_typhoon_nemotron_asr_model_files,
    get_lomasub_asr_model_files,
    get_typhoon_edge_asr_model_files,
    get_typhoon_edge_streaming_asr_model_files,
    get_visai_openspeech_offline_model_files,
    get_visai_openspeech_streaming_model_files,
    get_visai_openspeech_align_model_files,
    get_paxa_poopeyasr_model_files,
    get_pruksa_model_files,
    get_openthai_asr_edge_model_files,
    download_file,
)
from pythaiasr.typhoon import (
    FastConformerRNNT,
    RealtimeStreamASR,
    StreamingTranscriber,
    stream_from_mic,
    stream_from_file,
    list_audio_devices,
    extract_features,
    load_audio,
)
from pythaiasr.typhoon_nemotron_asr import (
    NemotronStreamingASR,
    NemotronASR,
    NemotronStreamASR,
    RealtimeStreamNemotron,
    extract_nemotron_features,
    TyphoonNemotronStreamingASR,
    TyphoonNemotronASR,
    TyphoonNemotronStreamASR,
    RealtimeStreamTyphoonNemotron,
    extract_typhoon_nemotron_features,
)
from pythaiasr.lomasub import (
    LomasubWhisperASR,
    LomasubASR,
    WhisperBPETokenizer,
    extract_whisper_features,
)
from pythaiasr.typhoon_edge import (
    TyphoonASREdge,
    TyphoonEdgeASR,
    TyphoonASREdgeStreaming,
    TyphoonEdgeStreamingASR,
)
from pythaiasr.visai_openspeech import (
    VisaiOpenSpeechOffline,
    VisaiOpenSpeechASR,
    VisaiOpenSpeechStreaming,
    VisaiOpenSpeechStreamingASR,
    VisaiStreamingSession,
)
from pythaiasr.visai_align import AlignError
from pythaiasr.paxa_poopeyasr import (
    PaxaPoopeyASR,
    PaxaPoopeyASR50M,
    PoopeyASR,
    PaxaPoopeyStream,
)
from pythaiasr.pruksa import (
    PruksaASR,
    PruksaOfflineASR,
    PruksaStreamingASR,
    PruksaStreamASR,
    PruksaStream,
    extract_pruksa_features,
)
from pythaiasr.openthai import OpenThaiASREdge, OpenThaiEdgeASR
from pythaiasr.diarization import (
    Diarization,
    NemotronDiarization,
    Nemotron3Diarization,
    diarize,
    asr_diarize,
    merge_same_speaker_segments,
    segments_to_rttm,
    extract_speaker_dict,
)

# Friendly aliases
TyphoonASR = FastConformerRNNT

# OpenThai2.1 ASR (iApp Technology): open weights under the OpenThai Community License 1.1
OPENTHAI_ASR_OFFLINE = "iapp/OpenThai2.1-ASR-Offline-20261212"
OPENTHAI_ASR_EDGE = "iapp/OpenThai2.1-ASR-Edge-20261205"
OPENTHAI_ASR_OFFLINE_MODELS = (
    "openthai_asr_offline",
    "openthai-asr-offline",
    OPENTHAI_ASR_OFFLINE,
)
OPENTHAI_ASR_EDGE_MODELS = (
    "openthai_asr_edge",
    "openthai-asr-edge",
    OPENTHAI_ASR_EDGE,
    "openthai_asr_edge_ctc",
    "openthai-asr-edge-ctc",
)
# Short names of Hugging Face Transformers models -> Hugging Face model id
_HF_MODEL_IDS = {name: OPENTHAI_ASR_OFFLINE for name in OPENTHAI_ASR_OFFLINE_MODELS}
# Extra `generate()` arguments per Hugging Face model id (as in the model card's usage example)
_WHISPER_GENERATE_KWARGS = {OPENTHAI_ASR_OFFLINE: {"language": "th", "task": "transcribe"}}



# VISAI OpenSpeech offline model names (also the models `align` accepts)
VISAI_OFFLINE_MODELS = (
    "visai_openspeech",
    "visai-openspeech",
    "visai_openspeech_offline",
    "visai-openspeech-offline",
    "visai_openspeech_offline_fp32",
    "visai-openspeech-offline-fp32",
    "visai_openspeech_offline_int8",
    "visai-openspeech-offline-int8",
    "visai_openspeech_offline_int4",
    "visai-openspeech-offline-int4",
    "visai_openspeech_offline_ctc",
    "visai_openspeech_offline_ctc_fp32",
    "visai_openspeech_offline_ctc_int8",
    "visai_openspeech_offline_ctc_int4",
    "VISAI-AI/visai-openspeech-offline-flash-preview",
    "pythainlp/pythaiasr-visai-openspeech-offline-flash-preview-onnx",
    "pythainlp/pythaiasr-visai-openspeech-offline-flash-preview-onnx-int8",
    "pythainlp/pythaiasr-visai-openspeech-offline-flash-preview-onnx-int4",
)


class ASR:
    def __init__(self, model: str="typhoon_asr", lm: bool=False, device: str=None) -> None:
        """
        :param str model: The ASR model name
        :param bool lm: Use language model (default is False and except *airesearch/wav2vec2-large-xlsr-53-th* model)
        :param str device: device
        
        **Options for model**
            * *typhoon_asr* / *typhoon-asr-realtime* (default) - Typhoon FastConformer RNN-T ONNX model (offline & realtime)
            * *typhoon_asr_edge* / *typhoon-asr-edge* (INT8) / *typhoon_asr_edge_fp32* / *pythainlp/pythaiasr-typhoon-asr-edge-onnx* (FP32) - Typhoon ASR Edge FastConformer TDT+CTC ONNX models
            * *typhoon_asr_edge_streaming* / *typhoon-asr-edge-streaming* (INT8) / *typhoon_asr_edge_streaming_int4* (INT4) / *typhoon_asr_edge_streaming_fp32* / *pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx* (FP32) - Typhoon ASR Edge Streaming FastConformer TDT+CTC ONNX models
            * *typhoon_nemotron_asr* / *wannaphong/typhoon-asr-streaming-nemotron-0.6b-int4-onnx* (INT4) / *wannaphong/typhoon-asr-streaming-nemotron-0.6b-fp32-onnx* (FP32) - Typhoon Nemotron 3.5 Streaming ASR ONNX models
            * *lomasub_open* / *pythainlp/pythaiasr-lomasub-open-onnx-int4* (INT4) / *lomasub_open_fp32* / *pythainlp/pythaiasr-lomasub-open-onnx* (FP32) - Lomasub Open distilled Whisper ONNX models
            * *visai_openspeech_offline* (FP32/INT8/INT4, decoder or `*_ctc*`) - VISAI OpenSpeech Offline Flash Preview ONNX models
            * *visai_openspeech_streaming* (FP32/INT8/INT4) - VISAI OpenSpeech Streaming Flash Preview ONNX models
            * *paxa_poopeyasr* / *paxa_poopeyasr_fp32* / *paxa_poopeyasr_int8* / *paxa_poopeyasr_int4* - Paxa PoopeyASR 50M ONNX models (Thai/English/Isan, offline & streaming with syllable timestamps)
            * *pruksa* / *pruksa_offline* / *geniustree/pruksa* - Genius-Tree Pruksa 618M Bidirectional FastConformer-RNNT ONNX INT8 model (Thai/English/Isan, CC-BY-SA-4.0)
            * *pruksa_stream* / *pruksa-stream* / *geniustree/pruksa-stream* - Genius-Tree Pruksa-Stream 619M 560ms FastConformer-RNNT ONNX INT8 model (Thai/English/Isan, CC-BY-SA-4.0)
            * *openthai_asr_edge* / *iapp/OpenThai2.1-ASR-Edge-20261205* (TDT head) / *openthai_asr_edge_ctc* (CTC head) - OpenThai2.1 ASR Edge 33M FastConformer ONNX model (CPU; open weights, OpenThai Community License 1.1)
            * *openthai_asr_offline* / *iapp/OpenThai2.1-ASR-Offline-20261212* - OpenThai2.1 ASR Offline 809M Whisper model (open weights, OpenThai Community License 1.1; requires pythaiasr[torch])
            * *airesearch/wav2vec2-large-xlsr-53-th* - AI RESEARCH - PyThaiNLP model (requires pythaiasr[torch])
            * *wannaphong/wav2vec2-large-xlsr-53-th-cv8-newmm* - Thai Wav2Vec2 with CommonVoice V8 (newmm tokenizer) + language model (requires pythaiasr[torch])
            * *wannaphong/wav2vec2-large-xlsr-53-th-cv8-deepcut* - Thai Wav2Vec2 with CommonVoice V8 (deepcut tokenizer) + language model (requires pythaiasr[torch])
            * *biodatlab/whisper-small-th-combined* - Thai Whisper small model (requires pythaiasr[torch])
            * *biodatlab/whisper-th-medium-combined* - Thai Whisper medium model (requires pythaiasr[torch])
            * *biodatlab/whisper-th-large-combined* - Thai Whisper large model (requires pythaiasr[torch])
            * *biodatlab/whisper-th-medium-timestamp* - Thai Whisper medium model with timestamp support (requires pythaiasr[torch])
        """
        self.model_name = model
        self.support_model = [
            "airesearch/wav2vec2-large-xlsr-53-th",
            "wannaphong/wav2vec2-large-xlsr-53-th-cv8-newmm",
            "wannaphong/wav2vec2-large-xlsr-53-th-cv8-deepcut",
            "biodatlab/whisper-small-th-combined",
            "biodatlab/whisper-th-medium-combined",
            "biodatlab/whisper-th-large-combined",
            "biodatlab/whisper-th-medium-timestamp",
            "typhoon_asr",
            "typhoon-asr-realtime",
            "wannaphong/typhoon-asr-realtime-onnx",
            "typhoon_nemotron_asr",
            "typhoon-nemotron-asr",
            "typhoon_nemotron_asr_int4",
            "typhoon-nemotron-asr-int4",
            "typhoon_nemotron_asr_fp32",
            "typhoon-nemotron-asr-fp32",
            "nemotron_asr",
            "nemotron-asr",
            "nemotron_asr_int4",
            "nemotron-asr-int4",
            "nemotron_asr_fp32",
            "nemotron-asr-fp32",
            "nemotron-3.5-asr-streaming-0.6b",
            "wannaphong/nemotron-3.5-asr-streaming-0.6b-onnx-int4",
            "wannaphong/typhoon-asr-streaming-nemotron-0.6b-int4-onnx",
            "wannaphong/typhoon-asr-streaming-nemotron-0.6b-fp32-onnx",
            "lomasub",
            "lomasub_open",
            "lomasub-open",
            "lomasub_open_int4",
            "lomasub-open-int4",
            "lomasub_open_fp32",
            "lomasub-open-fp32",
            "pythainlp/pythaiasr-lomasub-open-onnx-int4",
            "pythainlp/pythaiasr-lomasub-open-onnx",
            "typhoon_asr_edge",
            "typhoon-asr-edge",
            "typhoon_asr_edge_int8",
            "typhoon-asr-edge-int8",
            "typhoon_asr_edge_fp32",
            "typhoon-asr-edge-fp32",
            "pythainlp/pythaiasr-typhoon-asr-edge-onnx",
            "pythainlp/pythaiasr-typhoon-asr-edge-onnx-int8",
            "typhoon_asr_edge_streaming",
            "typhoon-asr-edge-streaming",
            "typhoon_asr_edge_streaming_int8",
            "typhoon-asr-edge-streaming-int8",
            "typhoon_asr_edge_streaming_int4",
            "typhoon-asr-edge-streaming-int4",
            "typhoon_asr_edge_streaming_fp32",
            "typhoon-asr-edge-streaming-fp32",
            "pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx",
            "pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx-int8",
            "pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx-int4",
            "visai_openspeech",
            "visai-openspeech",
            "visai_openspeech_offline",
            "visai-openspeech-offline",
            "visai_openspeech_offline_fp32",
            "visai-openspeech-offline-fp32",
            "visai_openspeech_offline_int8",
            "visai-openspeech-offline-int8",
            "visai_openspeech_offline_int4",
            "visai-openspeech-offline-int4",
            "visai_openspeech_offline_ctc",
            "visai_openspeech_offline_ctc_fp32",
            "visai_openspeech_offline_ctc_int8",
            "visai_openspeech_offline_ctc_int4",
            "VISAI-AI/visai-openspeech-offline-flash-preview",
            "pythainlp/pythaiasr-visai-openspeech-offline-flash-preview-onnx",
            "pythainlp/pythaiasr-visai-openspeech-offline-flash-preview-onnx-int8",
            "pythainlp/pythaiasr-visai-openspeech-offline-flash-preview-onnx-int4",
            "visai_openspeech_streaming",
            "visai-openspeech-streaming",
            "visai_openspeech_streaming_fp32",
            "visai-openspeech-streaming-fp32",
            "visai_openspeech_streaming_int8",
            "visai-openspeech-streaming-int8",
            "visai_openspeech_streaming_int4",
            "visai-openspeech-streaming-int4",
            "VISAI-AI/visai-openspeech-streaming-flash-preview",
            "pythainlp/pythaiasr-visai-openspeech-streaming-flash-preview-onnx",
            "pythainlp/pythaiasr-visai-openspeech-streaming-flash-preview-onnx-int8",
            "pythainlp/pythaiasr-visai-openspeech-streaming-flash-preview-onnx-int4",
            "paxa_poopeyasr",
            "paxa-poopeyasr",
            "poopeyasr",
            "paxa_poopeyasr_50m",
            "paxa-poopeyasr-50m",
            "paxa_poopeyasr_fp32",
            "paxa-poopeyasr-fp32",
            "paxa_poopeyasr_int8",
            "paxa-poopeyasr-int8",
            "paxa_poopeyasr_int4",
            "paxa-poopeyasr-int4",
            "paxalabs/paxa-poopeyasr-50m",
            "pythainlp/pythaiasr-paxa-poopeyasr-50m-onnx",
            "pythainlp/pythaiasr-paxa-poopeyasr-50m-onnx-int8",
            "pythainlp/pythaiasr-paxa-poopeyasr-50m-onnx-int4",
            "pruksa",
            "pruksa_offline",
            "pruksa-offline",
            "pruksa_int8",
            "pruksa-int8",
            "geniustree/pruksa",
            "pruksa_stream",
            "pruksa-stream",
            "pruksa_streaming",
            "pruksa-streaming",
            "pruksa_stream_int8",
            "pruksa-stream-int8",
            "geniustree/pruksa-stream",
            *OPENTHAI_ASR_EDGE_MODELS,
            *OPENTHAI_ASR_OFFLINE_MODELS,
        ]
        self.whisper_models = [
            "biodatlab/whisper-small-th-combined",
            "biodatlab/whisper-th-medium-combined",
            "biodatlab/whisper-th-large-combined",
            "biodatlab/whisper-th-medium-timestamp",
            *OPENTHAI_ASR_OFFLINE_MODELS,
        ]
        self.openthai_edge_models = list(OPENTHAI_ASR_EDGE_MODELS)
        self.typhoon_models = [
            "typhoon_asr",
            "typhoon-asr-realtime",
            "wannaphong/typhoon-asr-realtime-onnx",
        ]
        self.nemotron_models = [
            "typhoon_nemotron_asr",
            "typhoon-nemotron-asr",
            "typhoon_nemotron_asr_int4",
            "typhoon-nemotron-asr-int4",
            "typhoon_nemotron_asr_fp32",
            "typhoon-nemotron-asr-fp32",
            "nemotron_asr",
            "nemotron-asr",
            "nemotron_asr_int4",
            "nemotron-asr-int4",
            "nemotron_asr_fp32",
            "nemotron-asr-fp32",
            "nemotron-3.5-asr-streaming-0.6b",
            "wannaphong/nemotron-3.5-asr-streaming-0.6b-onnx-int4",
            "wannaphong/typhoon-asr-streaming-nemotron-0.6b-int4-onnx",
            "wannaphong/typhoon-asr-streaming-nemotron-0.6b-fp32-onnx",
        ]
        self.lomasub_models = [
            "lomasub",
            "lomasub_open",
            "lomasub-open",
            "lomasub_open_int4",
            "lomasub-open-int4",
            "lomasub_open_fp32",
            "lomasub-open-fp32",
            "pythainlp/pythaiasr-lomasub-open-onnx-int4",
            "pythainlp/pythaiasr-lomasub-open-onnx",
        ]
        self.typhoon_edge_models = [
            "typhoon_asr_edge",
            "typhoon-asr-edge",
            "typhoon_asr_edge_int8",
            "typhoon-asr-edge-int8",
            "typhoon_asr_edge_fp32",
            "typhoon-asr-edge-fp32",
            "pythainlp/pythaiasr-typhoon-asr-edge-onnx",
            "pythainlp/pythaiasr-typhoon-asr-edge-onnx-int8",
            "typhoon_asr_edge_streaming",
            "typhoon-asr-edge-streaming",
            "typhoon_asr_edge_streaming_int8",
            "typhoon-asr-edge-streaming-int8",
            "typhoon_asr_edge_streaming_int4",
            "typhoon-asr-edge-streaming-int4",
            "typhoon_asr_edge_streaming_fp32",
            "typhoon-asr-edge-streaming-fp32",
            "pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx",
            "pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx-int8",
            "pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx-int4",
        ]
        self.visai_offline_models = list(VISAI_OFFLINE_MODELS)
        self.visai_streaming_models = [
            "visai_openspeech_streaming",
            "visai-openspeech-streaming",
            "visai_openspeech_streaming_fp32",
            "visai-openspeech-streaming-fp32",
            "visai_openspeech_streaming_int8",
            "visai-openspeech-streaming-int8",
            "visai_openspeech_streaming_int4",
            "visai-openspeech-streaming-int4",
            "VISAI-AI/visai-openspeech-streaming-flash-preview",
            "pythainlp/pythaiasr-visai-openspeech-streaming-flash-preview-onnx",
            "pythainlp/pythaiasr-visai-openspeech-streaming-flash-preview-onnx-int8",
            "pythainlp/pythaiasr-visai-openspeech-streaming-flash-preview-onnx-int4",
        ]
        self.paxa_poopeyasr_models = [
            "paxa_poopeyasr",
            "paxa-poopeyasr",
            "poopeyasr",
            "paxa_poopeyasr_50m",
            "paxa-poopeyasr-50m",
            "paxa_poopeyasr_fp32",
            "paxa-poopeyasr-fp32",
            "paxa_poopeyasr_int8",
            "paxa-poopeyasr-int8",
            "paxa_poopeyasr_int4",
            "paxa-poopeyasr-int4",
            "paxalabs/paxa-poopeyasr-50m",
            "pythainlp/pythaiasr-paxa-poopeyasr-50m-onnx",
            "pythainlp/pythaiasr-paxa-poopeyasr-50m-onnx-int8",
            "pythainlp/pythaiasr-paxa-poopeyasr-50m-onnx-int4",
        ]
        self.pruksa_models = [
            "pruksa",
            "pruksa_offline",
            "pruksa-offline",
            "pruksa_int8",
            "pruksa-int8",
            "geniustree/pruksa",
        ]
        self.pruksa_stream_models = [
            "pruksa_stream",
            "pruksa-stream",
            "pruksa_streaming",
            "pruksa-streaming",
            "pruksa_stream_int8",
            "pruksa-stream-int8",
            "geniustree/pruksa-stream",
        ]
        assert self.model_name in self.support_model, f"Model {self.model_name} is not in supported models: {self.support_model}"
        self.lm = lm

        self.is_typhoon = self.model_name in self.typhoon_models
        self.is_typhoon_edge = self.model_name in self.typhoon_edge_models
        self.is_visai_offline = self.model_name in self.visai_offline_models
        self.is_visai_streaming = self.model_name in self.visai_streaming_models
        self.is_paxa_poopeyasr = self.model_name in self.paxa_poopeyasr_models
        self.is_pruksa = self.model_name in self.pruksa_models
        self.is_pruksa_stream = self.model_name in self.pruksa_stream_models
        self.is_openthai_edge = self.model_name in self.openthai_edge_models
        self.is_nemotron = self.model_name in self.nemotron_models
        self.is_lomasub = self.model_name in self.lomasub_models
        self.is_whisper = self.model_name in self.whisper_models

        if self.is_typhoon:
            dev = device if device is not None else "auto"
            self.model = FastConformerRNNT(device=dev)
            self.device = dev
            return

        if self.is_typhoon_edge:
            dev = device if device is not None else "auto"
            is_streaming = "streaming" in self.model_name
            if "fp32" in self.model_name or self.model_name in (
                "pythainlp/pythaiasr-typhoon-asr-edge-onnx",
                "pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx",
            ):
                prec = "fp32"
            elif "int4" in self.model_name:
                prec = "int4"
            else:
                prec = "int8"
            self.model = TyphoonASREdge(device=dev, precision=prec, streaming=is_streaming)
            self.device = dev
            return

        if self.is_nemotron:
            dev = device if device is not None else "auto"
            prec = "fp32" if "fp32" in self.model_name else "int4"
            self.model = NemotronStreamingASR(device=dev, precision=prec)
            self.device = dev
            return

        if self.is_lomasub:
            dev = device if device is not None else "auto"
            prec = (
                "fp32"
                if ("fp32" in self.model_name or self.model_name == "pythainlp/pythaiasr-lomasub-open-onnx")
                else "int4"
            )
            self.model = LomasubWhisperASR(device=dev, precision=prec)
            self.device = dev
            return

        if self.is_visai_offline:
            dev = device if device is not None else "auto"
            if "int4" in self.model_name:
                prec = "int4"
            elif "int8" in self.model_name:
                prec = "int8"
            else:
                prec = "fp32"
            mode = "ctc" if "_ctc" in self.model_name else "decoder"
            self.model = VisaiOpenSpeechOffline(device=dev, precision=prec, mode=mode)
            self.device = dev
            return

        if self.is_visai_streaming:
            dev = device if device is not None else "auto"
            if "int4" in self.model_name:
                prec = "int4"
            elif "int8" in self.model_name:
                prec = "int8"
            else:
                prec = "fp32"
            self.model = VisaiOpenSpeechStreaming(device=dev, precision=prec)
            self.device = dev
            return

        if self.is_paxa_poopeyasr:
            dev = device if device is not None else "auto"
            if "int4" in self.model_name:
                prec = "int4"
            elif "int8" in self.model_name:
                prec = "int8"
            else:
                prec = "fp32"
            self.model = PaxaPoopeyASR(device=dev, precision=prec)
            self.device = dev
            return

        if self.is_pruksa or self.is_pruksa_stream:
            dev = device if device is not None else "auto"
            self.model = PruksaASR(streaming=self.is_pruksa_stream, device=dev)
            self.device = dev
            return

        if self.is_openthai_edge:
            dev = device if device is not None else "auto"
            decoder = "ctc" if self.model_name.endswith("ctc") else "tdt"
            self.model = OpenThaiASREdge(decoder=decoder, device=dev)
            self.device = dev
            return


        if torch is None or torchaudio is None:
            raise ImportError(
                f"torch and torchaudio are required for {self.model_name}. "
                "Install them with: pip install pythaiasr[torch]"
            )

        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if self.is_whisper:
            from transformers import WhisperProcessor, WhisperForConditionalGeneration
            hf_model_id = _HF_MODEL_IDS.get(self.model_name, self.model_name)
            self.whisper_generate_kwargs = dict(_WHISPER_GENERATE_KWARGS.get(hf_model_id, {}))
            self.processor = WhisperProcessor.from_pretrained(hf_model_id)
            self.model = WhisperForConditionalGeneration.from_pretrained(hf_model_id).to(self.device)
        elif not self.lm:
            from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
            self.processor = Wav2Vec2Processor.from_pretrained(self.model_name)
            self.model = Wav2Vec2ForCTC.from_pretrained(self.model_name).to(self.device)
        else:
            from transformers import AutoProcessor, AutoModelForCTC
            self.processor = AutoProcessor.from_pretrained(self.model_name)
            self.model = AutoModelForCTC.from_pretrained(self.model_name).to(self.device)

    def speech_file_to_array_fn(self, batch: dict) -> dict:
        if torchaudio is None:
            raise ImportError("torchaudio is required for audio loading. Install it with: pip install torchaudio")
        speech_array, sampling_rate = torchaudio.load(batch["path"])
        batch["speech"] = speech_array[0]
        batch["sampling_rate"] = sampling_rate
        return batch

    def resample(self, batch: dict) -> dict:
        if torchaudio is None:
            raise ImportError("torchaudio is required for audio resampling. Install it with: pip install torchaudio")
        resampler = torchaudio.transforms.Resample(batch['sampling_rate'], 16_000)
        batch["speech"] = resampler(batch["speech"]).numpy()
        batch["sampling_rate"] = 16_000
        return batch

    def prepare_dataset(self, batch: dict) -> dict:
        batch["input_values"] = self.processor(batch["speech"], sampling_rate=batch["sampling_rate"]).input_values
        return batch
    
    def __call__(
        self,
        data: Union[str, np.ndarray],
        sampling_rate: int = 16_000,
        return_timestamps: Optional[Union[bool, str]] = None,
        timestamps: Optional[Union[bool, str]] = None,
    ) -> Union[str, dict]:
        """
        :param Union[str, np.ndarray] data: path of sound file or numpy array of the voice
        :param int sampling_rate: The sample rate
        :param Optional[Union[bool, str]] return_timestamps: If True, returns a dictionary with
            text, chunks, and timestamps. Can also be "word" or "char".
        :param Optional[Union[bool, str]] timestamps: Alias for return_timestamps.
        :return: Thai text string from ASR or dictionary with timestamps.
        :rtype: Union[str, dict]
        """
        use_timestamps = return_timestamps if return_timestamps is not None else timestamps
        if getattr(self, "is_typhoon", False):
            return self.model.transcribe(
                data,
                sample_rate=sampling_rate,
                return_timestamps=use_timestamps,
            )

        if getattr(self, "is_typhoon_edge", False):
            return self.model.transcribe(
                data,
                sampling_rate=sampling_rate,
                return_timestamps=use_timestamps,
            )

        if getattr(self, "is_nemotron", False):
            return self.model.transcribe(
                data,
                sampling_rate=sampling_rate,
                return_timestamps=use_timestamps,
            )

        if getattr(self, "is_lomasub", False):
            return self.model.transcribe(
                data,
                sampling_rate=sampling_rate,
                return_timestamps=use_timestamps,
            )

        if getattr(self, "is_visai_offline", False) or getattr(self, "is_visai_streaming", False):
            return self.model.transcribe(
                data,
                sampling_rate=sampling_rate,
                return_timestamps=use_timestamps,
            )

        if getattr(self, "is_paxa_poopeyasr", False):
            return self.model.transcribe(
                data,
                sampling_rate=sampling_rate,
                return_timestamps=use_timestamps,
            )

        if getattr(self, "is_pruksa", False) or getattr(self, "is_pruksa_stream", False):
            return self.model.transcribe(
                data,
                sampling_rate=sampling_rate,
                return_timestamps=use_timestamps,
            )

        if getattr(self, "is_openthai_edge", False):
            return self.model.transcribe(
                data,
                sampling_rate=sampling_rate,
                return_timestamps=use_timestamps,
            )



        b = {}
        if isinstance(data, np.ndarray):
            b["speech"] = data
            b["sampling_rate"] = sampling_rate
            _preprocessing = b
        else:
            b["path"] = data
            _preprocessing = self.speech_file_to_array_fn(b)
        
        if self.is_whisper:
            # Whisper model processing
            if b["sampling_rate"] != 16_000:
                speech_tensor = b["speech"] if isinstance(b["speech"], torch.Tensor) else torch.tensor(b["speech"])
                resampler = torchaudio.transforms.Resample(b['sampling_rate'], 16_000)
                b["speech"] = resampler(speech_tensor).numpy()
                b["sampling_rate"] = 16_000
            
            input_features = self.processor(b["speech"], sampling_rate=16_000, return_tensors="pt").input_features
            input_features = input_features.to(self.device)
            
            if use_timestamps:
                predicted_ids = self.model.generate(
                    input_features, return_timestamps=True, **getattr(self, "whisper_generate_kwargs", {})
                )
                pred_cpu = predicted_ids[0].cpu() if hasattr(predicted_ids[0], "cpu") else predicted_ids[0]
                chunks = []
                txt = ""
                try:
                    decoded = self.processor.tokenizer.decode(
                        pred_cpu,
                        skip_special_tokens=True,
                        output_offsets=True,
                    )
                    txt = decoded.get("text", "").strip()
                    raw_offsets = decoded.get("offsets", [])
                    for off in raw_offsets:
                        ts = off.get("timestamp", (0.0, 0.0))
                        c_text = off.get("text", "").strip()
                        s_time = round(float(ts[0]), 2) if ts[0] is not None else 0.0
                        e_time = round(float(ts[1]), 2) if ts[1] is not None else s_time
                        chunks.append({
                            "text": c_text,
                            "timestamp": (s_time, e_time),
                            "start": s_time,
                            "end": e_time,
                        })
                except Exception:
                    # Fallback decoding with timestamp tokens parsing
                    raw_text = self.processor.tokenizer.decode(pred_cpu, skip_special_tokens=False)
                    txt = self.processor.tokenizer.decode(pred_cpu, skip_special_tokens=True).strip()
                    import re
                    matches = list(re.finditer(r"<\|([0-9\.]+)\|>", raw_text))
                    for i in range(len(matches) - 1):
                        s_time = round(float(matches[i].group(1)), 2)
                        e_time = round(float(matches[i + 1].group(1)), 2)
                        seg_text = raw_text[matches[i].end():matches[i + 1].start()].strip()
                        if seg_text:
                            chunks.append({
                                "text": seg_text,
                                "timestamp": (s_time, e_time),
                                "start": s_time,
                                "end": e_time,
                            })
                return {
                    "text": txt,
                    "chunks": chunks,
                    "timestamps": chunks,
                }
            else:
                predicted_ids = self.model.generate(input_features, **getattr(self, "whisper_generate_kwargs", {}))
                txt = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
                return txt
        else:
            # Wav2Vec2 model processing
            a = self.prepare_dataset(b)
            input_dict = self.processor(a["input_values"][0], return_tensors="pt", padding=True).to(self.device)
            logits = self.model(input_dict.input_values).logits
            pred_ids = torch.argmax(logits, dim=-1)[0]

            if use_timestamps:
                ratio = getattr(self.model.config, "inputs_to_logits_ratio", 320)
                sr = b.get("sampling_rate", 16000)
                time_offset = ratio / float(sr)
                chunks = []
                offsets = []

                if self.lm:
                    try:
                        decoded = self.processor.decode(
                            logits.detach().cpu().numpy()[0],
                            output_word_offsets=True,
                        )
                        txt = getattr(decoded, "text", "")
                        offsets = getattr(decoded, "word_offsets", [])
                    except Exception:
                        txt = self.processor.batch_decode(logits.detach().cpu().numpy()).text[0]
                        offsets = []
                else:
                    pred_cpu = pred_ids.cpu() if hasattr(pred_ids, "cpu") else pred_ids
                    txt = self.processor.decode(pred_cpu)
                    try:
                        if use_timestamps == "char":
                            decoded = self.processor.decode(pred_cpu, output_char_offsets=True)
                            offsets = getattr(decoded, "char_offsets", [])
                        else:
                            decoded = self.processor.decode(pred_cpu, output_word_offsets=True)
                            offsets = getattr(decoded, "word_offsets", [])
                            if not offsets:
                                decoded_char = self.processor.decode(pred_cpu, output_char_offsets=True)
                                offsets = getattr(decoded_char, "char_offsets", [])
                    except Exception:
                        offsets = []

                for item in offsets:
                    c_text = item.get("word") or item.get("char") or ""
                    c_text = c_text.strip()
                    if not c_text:
                        continue
                    s_time = round(item.get("start_offset", 0) * time_offset, 2)
                    e_time = round(item.get("end_offset", 0) * time_offset, 2)
                    chunks.append({
                        "text": c_text,
                        "timestamp": (s_time, e_time),
                        "start": s_time,
                        "end": e_time,
                    })

                return {
                    "text": txt,
                    "chunks": chunks,
                    "timestamps": chunks,
                }
            else:
                if self.model_name == "airesearch/wav2vec2-large-xlsr-53-th":
                    txt = self.processor.decode(pred_ids)
                elif self.lm:
                    txt = self.processor.batch_decode(logits.detach().numpy()).text[0]
                else:
                    txt = self.processor.decode(pred_ids)
                return txt

_model_name = "typhoon_asr"
_model = None


def asr(
    data: Union[str, np.ndarray],
    model: str = _model_name,
    lm: bool = False,
    device: str = None,
    sampling_rate: int = 16_000,
    return_timestamps: Optional[Union[bool, str]] = None,
    timestamps: Optional[Union[bool, str]] = None,
) -> Union[str, dict]:
    """
    :param Union[str, np.ndarray] data: path of sound file or numpy array of the voice
    :param str model: The ASR model name (default: "typhoon_asr")
    :param bool lm: Use language model (for wav2vec2 models with LM)
    :param str device: device ("cpu", "cuda", "auto")
    :param int sampling_rate: The sample rate
    :param Optional[Union[bool, str]] return_timestamps: If True, returns a dictionary with
        text, chunks, and timestamps. Can also be "word" or "char".
    :param Optional[Union[bool, str]] timestamps: Alias for return_timestamps.
    :return: Thai text string from ASR or dictionary with timestamps.
    :rtype: Union[str, dict]

    **Options for model**
        * *typhoon_asr* / *typhoon-asr-realtime* (default) - Typhoon FastConformer RNN-T ONNX model
        * *typhoon_nemotron_asr* / *wannaphong/typhoon-asr-streaming-nemotron-0.6b-int4-onnx* (INT4) / *wannaphong/typhoon-asr-streaming-nemotron-0.6b-fp32-onnx* (FP32) - Typhoon Nemotron 3.5 Streaming ASR ONNX models
        * *lomasub_open* / *pythainlp/pythaiasr-lomasub-open-onnx-int4* (INT4) / *lomasub_open_fp32* / *pythainlp/pythaiasr-lomasub-open-onnx* (FP32) - Lomasub Open distilled Whisper ONNX models
        * *visai_openspeech_offline* (FP32/INT8/INT4, decoder or `*_ctc*`) - VISAI OpenSpeech Offline Flash Preview ONNX models
        * *visai_openspeech_streaming* (FP32/INT8/INT4) - VISAI OpenSpeech Streaming Flash Preview ONNX models
        * *paxa_poopeyasr* / *paxa_poopeyasr_fp32* / *paxa_poopeyasr_int8* / *paxa_poopeyasr_int4* - Paxa PoopeyASR 50M ONNX models (Thai/English/Isan, offline & streaming with syllable timestamps)
        * *pruksa* / *geniustree/pruksa* - Genius-Tree Pruksa 618M Offline FastConformer-RNNT ONNX INT8 model (Thai/English/Isan, CC-BY-SA-4.0)
        * *pruksa_stream* / *geniustree/pruksa-stream* - Genius-Tree Pruksa-Stream 619M 560ms FastConformer-RNNT ONNX INT8 model (Thai/English/Isan, CC-BY-SA-4.0)
        * *openthai_asr_edge* / *iapp/OpenThai2.1-ASR-Edge-20261205* (TDT head) / *openthai_asr_edge_ctc* (CTC head) - OpenThai2.1 ASR Edge 33M FastConformer ONNX model (CPU; open weights, OpenThai Community License 1.1)
        * *openthai_asr_offline* / *iapp/OpenThai2.1-ASR-Offline-20261212* - OpenThai2.1 ASR Offline 809M Whisper model (open weights, OpenThai Community License 1.1; requires pythaiasr[torch])
        * *airesearch/wav2vec2-large-xlsr-53-th* - AI RESEARCH - PyThaiNLP model (requires pythaiasr[torch])
        * *wannaphong/wav2vec2-large-xlsr-53-th-cv8-newmm* - Thai Wav2Vec2 with CommonVoice V8 (newmm tokenizer) (+ language model, requires pythaiasr[torch])
        * *wannaphong/wav2vec2-large-xlsr-53-th-cv8-deepcut* - Thai Wav2Vec2 with CommonVoice V8 (deepcut tokenizer) (+ language model, requires pythaiasr[torch])
        * *biodatlab/whisper-small-th-combined* - Thai Whisper small model (requires pythaiasr[torch])
        * *biodatlab/whisper-th-medium-combined* - Thai Whisper medium model (requires pythaiasr[torch])
        * *biodatlab/whisper-th-large-combined* - Thai Whisper large model (requires pythaiasr[torch])
        * *biodatlab/whisper-th-medium-timestamp* - Thai Whisper medium model with timestamp support (requires pythaiasr[torch])
    """
    global _model, _model_name
    if model != _model_name or _model is None:
        _model = ASR(model, lm=lm, device=device)
        _model_name = model

    return _model(
        data=data,
        sampling_rate=sampling_rate,
        return_timestamps=return_timestamps,
        timestamps=timestamps,
    )


_align_engines = {}  # (model, device) -> align-only VisaiOpenSpeechOffline, separate from asr()'s model
_align_lock = threading.Lock()


def _align_precision(model: str) -> str:
    if "int4" in model:
        return "int4"
    if "int8" in model:
        return "int8"
    return "fp32"


def align(
    data: Union[str, np.ndarray],
    text: str,
    model: str = "visai-openspeech-offline",
    sampling_rate: int = 16_000,
    levels: Union[str, tuple, list] = ("word", "char"),
    punct: bool = False,
    device: str = None,
) -> dict:
    """
    Forced alignment: given audio and its transcript, find when each word and character is spoken.

    The transcript is split into the model's tokens, the audio is cut into windows the way the VISAI OpenSpeech
    inference server cuts them (up to 30 s each, cut at pauses), and one CTC Viterbi path over all windows places
    every token in order. Alignment uses the VISAI OpenSpeech offline model's full encoder and CTC head only (no
    attention decoder, no CTC-only encoder; the streaming model is not used), loaded on the first call and kept per
    (model, device), separately from `asr`. It needs `pip install pythaiasr[align]` (sentencepiece, protobuf) and
    downloads the CTC log-probability graph (`ctc_lp.fp32.onnx`, 65 MB) on first use. Thread-safe.

    :param Union[str, np.ndarray] data: path of sound file or numpy array of the voice
    :param str text: the transcript of the audio
    :param str model: a VISAI OpenSpeech offline model name (default: "visai-openspeech-offline"); the precision
        (FP32, INT8, INT4) of the name selects the encoder, the CTC head is FP32
    :param int sampling_rate: The sample rate of `data` when it is an array
    :param levels: any of "word", "char", "token" (tuple / list, or a comma separated string)
    :param bool punct: align punctuation and symbols as written (default False: they are returned as
        zero-length, unaligned points at the end of the character before them)
    :param str device: device ("cpu", "cuda", "auto")
    :return: dict with `ok`, `frame_seconds`, `windows`, `score`, `tokens_aligned`, `tokens_unaligned` and, per
        level, `words` / `chars` / `tokens` lists (times in seconds from the start of the audio)
    :rtype: dict
    :raises AlignError: the transcript or audio is empty, the transcript has more tokens than the audio has frames,
        has no alignment on this audio, or is too long to align in one pass

    **Example:**
        .. code-block:: python

            from pythaiasr import align

            res = align("audio.wav", "สวัสดีครับ ยินดีต้อนรับ")
            for w in res["words"]:
                print(w["text"], w["start"], w["end"])
    """
    if model not in VISAI_OFFLINE_MODELS:
        raise ValueError(
            f"align supports the VISAI OpenSpeech offline models {list(VISAI_OFFLINE_MODELS)}, not {model!r}"
        )
    # Checks that need no model file run before the engine (spec.json, tokenizer) is built
    from pythaiasr.visai_openspeech import _align_levels, _prepare_audio, _require_align_deps

    from pythaiasr.visai_align import spoken_view

    levels = _align_levels(levels)
    _require_align_deps()
    if not isinstance(text, str) or not text.strip():
        raise AlignError("the transcript is empty")
    if not punct and not spoken_view(text)[0].strip():
        raise AlignError("nothing to align: the transcript has only punctuation and symbols")
    audio = _prepare_audio(data, sampling_rate=sampling_rate, target_sr=16_000)
    if len(audio) == 0:
        raise AlignError("the audio is empty")

    dev = device if device is not None else "auto"
    key = (model, dev)
    with _align_lock:  # one engine per (model, device); the local reference stays valid for this call
        engine = _align_engines.get(key)
        if engine is None:
            engine = VisaiOpenSpeechOffline(device=dev, precision=_align_precision(model), mode="align")
            _align_engines[key] = engine

    return engine.align(audio, text, sampling_rate=16_000, levels=levels, punct=punct)


def stream_asr(
    model: str = _model_name,
    lm: bool = False,
    device: str = None, 
    chunk_duration: float = None,
    sampling_rate: int = 16_000,
    return_timestamps: bool = False,
    timestamps: Optional[bool] = None,
):
    """
    Stream audio from microphone/soundcard and perform real-time ASR.
    
    :param str model: The ASR model name (default: "typhoon_asr")
    :param bool lm: Use language model (for wav2vec2 models with LM)
    :param str device: device
    :param float chunk_duration: Duration of each audio chunk in seconds (default: 0.48s for Typhoon, 5.0s for others)
    :param int sampling_rate: The sample rate (default: 16000)
    :param bool return_timestamps: If True, yields dict with text and timestamp tuple for each chunk
    :param Optional[bool] timestamps: Alias for return_timestamps
    :yield: Thai text transcription (or dict with timestamp) from each audio chunk
    
    **Options for model**
        * *typhoon_asr* / *typhoon-asr-realtime* (default) - Typhoon FastConformer RNN-T ONNX model (recommended for streaming)
        * *typhoon_nemotron_asr* / *typhoon-nemotron-asr* - Typhoon Nemotron 3.5 Streaming ASR ONNX model
        * *lomasub_open* / *pythainlp/pythaiasr-lomasub-open-onnx-int4* (INT4) / *lomasub_open_fp32* / *pythainlp/pythaiasr-lomasub-open-onnx* (FP32) - Lomasub Open distilled Whisper ONNX models
        * *visai_openspeech_streaming* (FP32/INT8/INT4) - VISAI OpenSpeech Streaming Flash Preview ONNX models
        * *paxa_poopeyasr* / *paxa_poopeyasr_fp32* / *paxa_poopeyasr_int8* / *paxa_poopeyasr_int4* - Paxa PoopeyASR 50M ONNX models (Thai/English/Isan, 0.64s chunk streaming)
        * *pruksa_stream* / *geniustree/pruksa-stream* - Genius-Tree Pruksa-Stream 619M 560ms FastConformer-RNNT ONNX INT8 model (0.56s chunk streaming)
        * *airesearch/wav2vec2-large-xlsr-53-th* - AI RESEARCH - PyThaiNLP model (requires pythaiasr[torch])
        * *wannaphong/wav2vec2-large-xlsr-53-th-cv8-newmm* - Thai Wav2Vec2 with CommonVoice V8 (newmm tokenizer) (+ language model, requires pythaiasr[torch])
        * *wannaphong/wav2vec2-large-xlsr-53-th-cv8-deepcut* - Thai Wav2Vec2 with CommonVoice V8 (deepcut tokenizer) (+ language model, requires pythaiasr[torch])
        * *biodatlab/whisper-small-th-combined* - Thai Whisper small model (requires pythaiasr[torch])
        * *biodatlab/whisper-th-medium-combined* - Thai Whisper medium model (requires pythaiasr[torch])
        * *biodatlab/whisper-th-large-combined* - Thai Whisper large model (requires pythaiasr[torch])
        * *biodatlab/whisper-th-medium-timestamp* - Thai Whisper medium model with timestamp support (requires pythaiasr[torch])
    
    **Example:**
        .. code-block:: python
        
            from pythaiasr import stream_asr
            
            # Stream audio with Typhoon ASR and print transcriptions
            for transcription in stream_asr(model="typhoon_asr"):
                print(transcription)
                # Press Ctrl+C to stop
    """
    try:
        import pyaudio
    except ImportError:
        raise ImportError(
            "pyaudio is required for audio streaming. "
            "Install it with: pip install pyaudio"
        )
    
    global _model, _model_name
    if model != _model_name or _model is None:
        _model = ASR(model, lm=lm, device=device)
        _model_name = model
    
    if chunk_duration is None:
        if getattr(_model, "is_visai_streaming", False):
            chunk_duration = 0.40
        elif getattr(_model, "is_paxa_poopeyasr", False):
            chunk_duration = 0.64
        elif getattr(_model, "is_pruksa_stream", False) or getattr(_model, "is_pruksa", False):
            chunk_duration = 0.56
        elif getattr(_model, "is_nemotron", False):
            chunk_duration = 0.56
        elif _model.is_typhoon:
            chunk_duration = 0.48
        else:
            chunk_duration = 5.0

    use_timestamps = return_timestamps or bool(timestamps)

    # If Typhoon, Nemotron, or VISAI Streaming model, use stateful realtime stream session
    streamer = None
    if _model.is_typhoon:
        streamer = RealtimeStreamASR(
            model=_model.model,
            sample_rate=sampling_rate,
            step_sec=chunk_duration,
        )
    elif getattr(_model, "is_nemotron", False):
        streamer = NemotronStreamASR(
            model=_model.model,
            sample_rate=sampling_rate,
            step_sec=chunk_duration,
        )
    elif getattr(_model, "is_visai_streaming", False):
        streamer = _model.model.create_stream()
    elif getattr(_model, "is_paxa_poopeyasr", False):
        streamer = _model.model.stream()
    elif getattr(_model, "is_pruksa_stream", False) or getattr(_model, "is_pruksa", False):
        streamer = _model.model.stream(sample_rate=sampling_rate, step_sec=chunk_duration)


    # Initialize PyAudio
    audio = pyaudio.PyAudio()
    
    # Calculate chunk size
    chunk_size = int(sampling_rate * chunk_duration)
    stream_elapsed = 0.0
    
    try:
        # Open stream
        stream = audio.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=sampling_rate,
            input=True,
            frames_per_buffer=chunk_size
        )
        
        print(f"Recording audio from microphone... (chunk duration: {chunk_duration}s)")
        print("Press Ctrl+C to stop.")
        
        while True:
            audio_data = stream.read(chunk_size, exception_on_overflow=False)
            audio_array = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
            chunk_time_start = round(stream_elapsed, 2)
            stream_elapsed += len(audio_array) / float(sampling_rate)
            chunk_time_end = round(stream_elapsed, 2)
            
            if streamer is not None:
                transcription = streamer.process_chunk(audio_array)
            else:
                transcription = _model(data=audio_array, sampling_rate=sampling_rate)
            
            if transcription and transcription.strip():
                if use_timestamps:
                    yield {
                        "text": transcription,
                        "timestamp": (chunk_time_start, chunk_time_end),
                        "start": chunk_time_start,
                        "end": chunk_time_end,
                    }
                else:
                    yield transcription
                
    except KeyboardInterrupt:
        print("\nStopping audio stream...")
    finally:
        if streamer is not None:
            trailing = streamer.flush()
            if trailing and trailing.strip():
                if use_timestamps:
                    yield {
                        "text": trailing,
                        "timestamp": (round(stream_elapsed, 2), round(stream_elapsed, 2)),
                        "start": round(stream_elapsed, 2),
                        "end": round(stream_elapsed, 2),
                    }
                else:
                    yield trailing

        if 'stream' in locals():
            stream.stop_stream()
            stream.close()
        audio.terminate()


__all__ = [
    "ASR",
    "asr",
    "align",
    "AlignError",
    "stream_asr",
    "Diarization",
    "NemotronDiarization",
    "Nemotron3Diarization",
    "diarize",
    "asr_diarize",
    "merge_same_speaker_segments",
    "segments_to_rttm",
    "extract_speaker_dict",
    "FastConformerRNNT",
    "TyphoonASR",
    "TyphoonASREdge",
    "TyphoonEdgeASR",
    "TyphoonASREdgeStreaming",
    "TyphoonEdgeStreamingASR",
    "VisaiOpenSpeechOffline",
    "VisaiOpenSpeechASR",
    "VisaiOpenSpeechStreaming",
    "VisaiOpenSpeechStreamingASR",
    "VisaiStreamingSession",
    "PaxaPoopeyASR",
    "PaxaPoopeyASR50M",
    "PoopeyASR",
    "PaxaPoopeyStream",
    "PruksaASR",
    "PruksaOfflineASR",
    "PruksaStreamingASR",
    "PruksaStreamASR",
    "PruksaStream",
    "extract_pruksa_features",
    "OpenThaiASREdge",
    "OpenThaiEdgeASR",
    "RealtimeStreamASR",
    "StreamingTranscriber",
    "NemotronStreamingASR",
    "NemotronASR",
    "NemotronStreamASR",
    "RealtimeStreamNemotron",
    "extract_nemotron_features",
    "TyphoonNemotronStreamingASR",
    "TyphoonNemotronASR",
    "TyphoonNemotronStreamASR",
    "RealtimeStreamTyphoonNemotron",
    "extract_typhoon_nemotron_features",
    "LomasubWhisperASR",
    "LomasubASR",
    "WhisperBPETokenizer",
    "extract_whisper_features",
    "stream_from_mic",
    "stream_from_file",
    "list_audio_devices",
    "extract_features",
    "load_audio",
    "get_pythaiasr_path",
    "get_typhoon_model_files",
    "get_diarization_model_files",
    "get_nemotron_diarization_model_files",
    "get_nemotron_asr_model_files",
    "get_typhoon_nemotron_asr_model_files",
    "get_lomasub_asr_model_files",
    "get_typhoon_edge_asr_model_files",
    "get_typhoon_edge_streaming_asr_model_files",
    "get_visai_openspeech_offline_model_files",
    "get_visai_openspeech_streaming_model_files",
    "get_visai_openspeech_align_model_files",
    "get_paxa_poopeyasr_model_files",
    "get_pruksa_model_files",
    "get_openthai_asr_edge_model_files",
    "download_file",
]

