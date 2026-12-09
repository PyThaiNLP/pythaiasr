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

ONNX-based offline and streaming Thai ASR models from VISAI OpenSpeech.

.. autoclass:: VisaiOpenSpeechOffline
   :members:

.. autoclass:: VisaiOpenSpeechStreaming
   :members:

.. autoclass:: VisaiStreamingSession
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

.. autofunction:: get_lomasub_asr_model_files

.. autofunction:: get_diarization_model_files

.. autofunction:: get_nemotron_diarization_model_files
