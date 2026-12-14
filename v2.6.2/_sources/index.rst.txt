.. currentmodule:: pythaiasr

PyThaiASR
=========

Open Source Thai Automatic Speech Recognition (ASR) library in Python.

Core ASR
--------

.. autoclass:: ASR
   :members:

.. autofunction:: asr

.. autofunction:: stream_asr

.. autofunction:: align

Typhoon ASR
-----------

ONNX-based Thai ASR models from Typhoon, including FastConformer RNNT, Edge, and Nemotron streaming models.

.. autoclass:: FastConformerRNNT
   :members:

.. autoclass:: TyphoonASREdge
   :members:

.. autoclass:: TyphoonASREdgeStreaming
   :members:

.. autoclass:: TyphoonNemotronStreamingASR
   :members:

.. autoclass:: RealtimeStreamASR
   :members:

.. autoclass:: StreamingTranscriber
   :members:

.. autoclass:: RealtimeStreamTyphoonNemotron
   :members:

.. autofunction:: extract_typhoon_nemotron_features

VISAI OpenSpeech
----------------

ONNX-based offline and streaming Thai ASR models from `VISAI-AI <https://huggingface.co/VISAI-AI>`_
(ONNX exports hosted at ``pythainlp/pythaiasr-visai-openspeech-offline-flash-preview-onnx`` and
``pythainlp/pythaiasr-visai-openspeech-streaming-flash-preview-onnx``).

- **Offline**: ``visai_openspeech_offline`` (FP32), ``visai_openspeech_offline_int8`` (INT8),
  ``visai_openspeech_offline_int4`` (INT4), plus fast CTC-only variants (``visai_openspeech_offline_ctc*``).
- **Streaming**: ``visai_openspeech_streaming`` (FP32), ``visai_openspeech_streaming_int8`` (INT8),
  ``visai_openspeech_streaming_int4`` (INT4).

.. code-block:: python

    from pythaiasr import asr

    # Offline (decoder mode)
    print(asr("sample.wav", model="visai_openspeech_offline_int8"))

    # Offline (fast CTC-only mode)
    print(asr("sample.wav", model="visai_openspeech_offline_ctc_int4"))

    # Streaming
    print(asr("sample.wav", model="visai_openspeech_streaming_int8"))

.. autoclass:: VisaiOpenSpeechOffline
   :members:

.. autoclass:: VisaiOpenSpeechStreaming
   :members:

.. autoclass:: VisaiStreamingSession
   :members:

Paxa PoopeyASR 50M
------------------

ONNX-based syllable-rate ASR model exported from
`paxalabs/paxa-poopeyasr-50m <https://huggingface.co/paxalabs/paxa-poopeyasr-50m>`_
(`GitHub <https://github.com/paxalabs/paxa-poopeyasr>`_, Apache-2.0; ONNX weights hosted at
``pythainlp/pythaiasr-paxa-poopeyasr-50m-onnx``). Supports Thai, English, Thai-English
code-switching, and Isan, with both whole-clip (offline) and live streaming inference plus
syllable-level timestamps.

- **FP32** (~193 MB): ``paxa_poopeyasr`` / ``paxa_poopeyasr_fp32``
- **INT8** (~55 MB): ``paxa_poopeyasr_int8``
- **INT4** (~39 MB): ``paxa_poopeyasr_int4``

.. code-block:: python

    from pythaiasr import asr, PaxaPoopeyASR

    # Offline transcription with syllable timestamps
    res = asr("sample.wav", model="paxa_poopeyasr_int8", return_timestamps=True)
    print(res["text"])
    for s in res["syllables"]:
        print(s["start"], s["end"], s["text"])

    # Streaming transcription
    eng = PaxaPoopeyASR(precision="int4")
    print(eng.transcribe("sample.wav", stream=True))

.. autoclass:: PaxaPoopeyASR
   :members:

.. autoclass:: PaxaPoopeyStream
   :members:

Genius-Tree Pruksa & Pruksa-Stream
----------------------------------

ONNX INT8 FastConformer-RNNT Thai & Thai-English ASR models released by
`Genius-Tree Co., Ltd. <https://geniustree.co.th>`_ under ``CC-BY-SA-4.0``
(hosted directly at `geniustree/pruksa <https://huggingface.co/geniustree/pruksa>`_ and
`geniustree/pruksa-stream <https://huggingface.co/geniustree/pruksa-stream>`_).
Supports Thai, English, Thai-English code-switching, and Isan dialect with pure NumPy +
ONNX Runtime CPU/GPU inference (~632 MB INT8, zero PyTorch/NeMo dependency).

- **Offline (618M, 80-mel Bidirectional)**: ``pruksa`` / ``pruksa_offline`` / ``geniustree/pruksa``
- **Streaming (619M, 128-mel 560ms)**: ``pruksa_stream`` / ``pruksa-stream`` / ``geniustree/pruksa-stream``

.. code-block:: python

    from pythaiasr import asr, PruksaASR

    # Offline transcription
    print(asr("sample.wav", model="pruksa"))

    # Streaming 560ms transcription with timestamps
    res = asr("sample.wav", model="pruksa_stream", return_timestamps=True)
    print(res["text"])

.. autoclass:: PruksaASR
   :members:

.. autoclass:: PruksaStreamingASR
   :members:

.. autoclass:: PruksaStream
   :members:

OpenThai2.1 ASR
---------------

Open-weight Thai ASR models from iApp Technology, released under the
`OpenThai Community License 1.1 <https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205/blob/main/LICENSE>`_
(not an OSI-approved open-source licence; read it before use).

- **OpenThai2.1 ASR Edge** (33M FastConformer, TDT + CTC heads, ONNX Runtime on a CPU):
  ``openthai_asr_edge`` / ``iapp/OpenThai2.1-ASR-Edge-20261205`` (TDT head), ``openthai_asr_edge_ctc`` (CTC head).
  The ONNX files come from the ``onnx/`` folder of
  `iapp/OpenThai2.1-ASR-Edge-20261205 <https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205>`_.
- **OpenThai2.1 ASR Offline** (809M Whisper, requires ``pythaiasr[torch]``):
  ``openthai_asr_offline`` / ``iapp/OpenThai2.1-ASR-Offline-20261212``.
- **OpenThai2.1 ASR Streaming** (``iapp/OpenThai2.1-ASR-Streaming-20261202``) needs NVIDIA NeMo and is not wrapped;
  see its `model card <https://huggingface.co/iapp/OpenThai2.1-ASR-Streaming-20261202>`_.

.. code-block:: python

    from pythaiasr import asr, OpenThaiASREdge

    print(asr("sample.wav", model="openthai_asr_edge"))
    print(asr("sample.wav", model="openthai_asr_offline"))

    engine = OpenThaiASREdge(decoder="ctc")
    print(engine.transcribe("sample.wav"))

.. autoclass:: OpenThaiASREdge
   :members:

Forced alignment
----------------

Given audio and its transcript, :func:`align` finds when each word and character is spoken, with the VISAI
OpenSpeech offline model's CTC head. It is a port of the forced alignment in
`visai-openspeech-inference-server <https://github.com/visai-ai/visai-openspeech-inference-server>`_ (Apache-2.0)
and needs the ``sentencepiece`` and ``protobuf`` packages (``pip install pythaiasr[align]``). It loads only the
tokenizer, the offline model's full encoder and its CTC log-probability head ``ctc_lp.fp32.onnx`` (65 MB, downloaded
on first use from a pinned revision of ``VISAI-AI/visai-openspeech-offline-flash-preview`` and checked by SHA-256;
the model files are CC BY-SA 4.0, separate from the Apache-2.0 code). Input checks run before any ONNX graph is
loaded or downloaded (``spec.json`` and the tokenizer may be fetched first for the token checks); the CTC head file
is hashed before it is loaded. Long audio is cut into windows the way the inference server cuts them. Alignment always uses
the offline model.

.. code-block:: python

    from pythaiasr import align

    res = align("tests/test.wav", "และนี่ เป็นการทดสอบ เสียงภาษาไทย", levels=("word", "char"))
    print(res["score"])  # 0 to 1: how well the transcript matches the audio
    for w in res["words"]:
        print(w["start"], w["end"], w["text"])

The result is a dict with ``ok``, ``score``, ``frame_seconds``, ``windows``, ``tokens_aligned``,
``tokens_unaligned`` and, per requested level:

- ``words``: whitespace-separated chunks of the transcript with ``text``, ``char_start``, ``char_end``, ``start``,
  ``end`` (seconds) and ``aligned``;
- ``chars``: each non-space character with ``char``, ``index``, ``start``, ``end`` and ``aligned``;
- ``tokens``: each model token with ``text``, ``char_start``, ``char_end``, ``start``, ``end``, ``aligned`` and
  ``score``.

Times have 80 ms resolution; character times are good to about 0.1 s. With ``punct=False`` (default) punctuation
and symbols are removed before tokenization (so ``tokens_unaligned`` does not count them) and returned in ``chars``
as zero-length points with ``aligned`` false. :class:`AlignError` (a ``ValueError``) is raised when the transcript
or audio is empty, the transcript has more tokens than the audio has frames, has no alignment on this audio, or is
too long to align in one pass.

.. autoclass:: AlignError

Lomasub Whisper ASR
-------------------

ONNX-based Whisper ASR model for Thai.

.. autoclass:: LomasubWhisperASR
   :members:

.. autoclass:: WhisperBPETokenizer
   :members:

.. autofunction:: extract_whisper_features

Speaker Diarization
-------------------

Speaker diarization and combined ASR + diarization utilities.

.. autoclass:: Diarization
   :members:

.. autoclass:: NemotronDiarization
   :members:

.. autofunction:: diarize

.. autofunction:: asr_diarize

.. autofunction:: merge_same_speaker_segments

.. autofunction:: segments_to_rttm

.. autofunction:: extract_speaker_dict

Audio & Streaming Utilities
---------------------------

.. autofunction:: load_audio

.. autofunction:: extract_features

.. autofunction:: stream_from_mic

.. autofunction:: stream_from_file

.. autofunction:: list_audio_devices

Model Download & Cache Utilities
--------------------------------

.. autofunction:: get_pythaiasr_path

.. autofunction:: download_file

.. autofunction:: get_typhoon_model_files

.. autofunction:: get_typhoon_edge_asr_model_files

.. autofunction:: get_typhoon_edge_streaming_asr_model_files

.. autofunction:: get_typhoon_nemotron_asr_model_files

.. autofunction:: get_visai_openspeech_offline_model_files

.. autofunction:: get_visai_openspeech_streaming_model_files

.. autofunction:: get_visai_openspeech_align_model_files

.. autofunction:: get_paxa_poopeyasr_model_files

.. autofunction:: get_pruksa_model_files

.. autofunction:: get_lomasub_asr_model_files

.. autofunction:: get_diarization_model_files

.. autofunction:: get_nemotron_diarization_model_files
