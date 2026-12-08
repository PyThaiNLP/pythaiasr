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

.. autofunction:: get_lomasub_asr_model_files

.. autofunction:: get_diarization_model_files

.. autofunction:: get_nemotron_diarization_model_files
