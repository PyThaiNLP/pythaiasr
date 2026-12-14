# PyThaiASR

Python Thai Automatic Speech Recognition

 <a href="https://pypi.python.org/pypi/pythaiasr"><img alt="pypi" src="https://img.shields.io/pypi/v/pythaiasr.svg"/></a><a href="https://opensource.org/licenses/Apache-2.0"><img alt="License" src="https://img.shields.io/badge/License-Apache%202.0-blue.svg"/></a><a href="https://pepy.tech/project/pythaiasr"><img alt="Download" src="https://pepy.tech/badge/pythaiasr/month"/></a>[![Coverage Status](https://coveralls.io/repos/github/PyThaiNLP/pythaiasr/badge.svg)](https://coveralls.io/github/PyThaiNLP/pythaiasr)

PyThaiASR is a Python package for Automatic Speech Recognition with focus on Thai language. It have offline thai automatic speech recognition model.

License: [Apache-2.0 License](https://github.com/PyThaiNLP/pythaiasr/blob/main/LICENSE)

Google Colab: [Link Google colab](https://colab.research.google.com/github/PyThaiNLP/pythaiasr/blob/main/examples/pythaiasr_timestamps_diarize.ipynb)

## Install

```sh
pip install pythaiasr
```

By default, PyThaiASR uses **Typhoon ASR** powered by ONNX Runtime for low-latency, lightweight offline and realtime speech recognition on CPU and GPU. On first use, Typhoon model files are automatically downloaded to `~/pythaiasr-data/typhoon-asr-realtime/`.

**For PyTorch & Transformers models (Wav2Vec2 / Whisper):**
If you want to use the Wav2Vec2 or Whisper models:

```sh
pip install pythaiasr[torch]
```

**For Wav2Vec2 with language model:**
If you want to use `wannaphong/wav2vec2-large-xlsr-53-th-cv8-*` with a language model:

```sh
pip install pythaiasr[lm]
pip install https://github.com/kpu/kenlm/archive/refs/heads/master.zip
```

**For live audio streaming:**
If you want to stream live audio from your microphone:

```sh
pip install pythaiasr[stream]
```

**For Sherpa-ONNX Diarization Backend (Optional):**
PyThaiASR includes a built-in ONNX diarization engine out-of-the-box requiring no extra dependencies. If you prefer using the optional Sherpa-ONNX backend:

```sh
pip install pythaiasr[diarize]
```

**For forced alignment (`align`):**
Forced alignment tokenizes the transcript with the model's SentencePiece tokenizer:

```sh
pip install pythaiasr[align]
```

## Usage

### File-based ASR

```python
from pythaiasr import asr

file = "sample.wav"

# Uses Typhoon ASR (FastConformer RNN-T ONNX) by default
print(asr(file))

# Use Typhoon ASR Edge (FastConformer TDT+CTC, INT8 ONNX or FP32 ONNX)
print(asr(file, model="typhoon_asr_edge"))
# print(asr(file, model="typhoon_asr_edge_fp32"))
# print(asr(file, model="pythainlp/pythaiasr-typhoon-asr-edge-onnx"))

# Use Typhoon ASR Edge Streaming (INT8, INT4, or FP32 ONNX)
print(asr(file, model="typhoon_asr_edge_streaming"))
# print(asr(file, model="typhoon_asr_edge_streaming_int4"))
# print(asr(file, model="pythainlp/pythaiasr-typhoon-asr-edge-streaming-onnx"))

# Use Typhoon Nemotron 3.5 Streaming ASR (INT4 ONNX)
print(asr(file, model="typhoon_nemotron_asr"))

# Use Lomasub Open distilled Whisper (INT4 ONNX or FP32 ONNX)
print(asr(file, model="lomasub_open"))
# print(asr(file, model="pythainlp/pythaiasr-lomasub-open-onnx-int4"))
# print(asr(file, model="pythainlp/pythaiasr-lomasub-open-onnx"))

# Use VISAI OpenSpeech Offline (FP32, INT8, or INT4 ONNX; decoder or ctc)
print(asr(file, model="visai_openspeech_offline_int8"))
# print(asr(file, model="visai_openspeech_offline_int4"))
# print(asr(file, model="visai_openspeech_offline_fp32"))
# print(asr(file, model="visai_openspeech_offline_ctc_int4"))
# print(asr(file, model="pythainlp/pythaiasr-visai-openspeech-offline-flash-preview-onnx"))

# Use VISAI OpenSpeech Streaming (FP32, INT8, or INT4 ONNX)
print(asr(file, model="visai_openspeech_streaming_int8"))
# print(asr(file, model="visai_openspeech_streaming_int4"))
# print(asr(file, model="visai_openspeech_streaming_fp32"))
# print(asr(file, model="pythainlp/pythaiasr-visai-openspeech-streaming-flash-preview-onnx"))

# Use Paxa PoopeyASR 50M (FP32, INT8, or INT4 ONNX; Thai/English/Isan, syllable timestamps & streaming)
print(asr(file, model="paxa_poopeyasr"))
# print(asr(file, model="paxa_poopeyasr_int8"))
# print(asr(file, model="paxa_poopeyasr_int4"))
# print(asr(file, model="pythainlp/pythaiasr-paxa-poopeyasr-50m-onnx"))

# Use Genius-Tree Pruksa & Pruksa-Stream (618M/619M FastConformer-RNNT INT8 ONNX; Thai/English/Isan, CC-BY-SA-4.0)
print(asr(file, model="pruksa"))
# print(asr(file, model="pruksa_stream"))
# print(asr(file, model="geniustree/pruksa"))
# print(asr(file, model="geniustree/pruksa-stream"))

# Use OpenThai2.1 ASR Edge (33M FastConformer TDT+CTC ONNX, runs on a CPU; open weights, see "OpenThai2.1 ASR" below)
print(asr(file, model="openthai_asr_edge"))
# print(asr(file, model="openthai_asr_edge_ctc"))
# print(asr(file, model="iapp/OpenThai2.1-ASR-Edge-20261205"))

# With timestamps (returns dictionary with 'text', 'chunks', and 'timestamps')
result = asr(file, return_timestamps=True)
print(result["text"])
for chunk in result["chunks"]:
    print(f"[{chunk['start']:.2f}s -> {chunk['end']:.2f}s] {chunk['text']}")

# Or explicitly select another model (requires pythaiasr[torch])
# print(asr(file, model="airesearch/wav2vec2-large-xlsr-53-th"))
# print(asr(file, model="biodatlab/whisper-small-th-combined"))
# print(asr(file, model="biodatlab/whisper-th-medium-timestamp", return_timestamps=True))
# print(asr(file, model="openthai_asr_offline"))  # iapp/OpenThai2.1-ASR-Offline-20261212, see "OpenThai2.1 ASR" below

```

### OpenThai2.1 ASR

Three open-weight Thai models from iApp Technology. PyThaiASR runs two of them:

| Model | For | `model=` | Install |
| --- | --- | --- | --- |
| [OpenThai2.1 ASR Offline](https://huggingface.co/iapp/OpenThai2.1-ASR-Offline-20261212) (`iapp/OpenThai2.1-ASR-Offline-20261212`) | recorded audio; 809M Whisper model (Hugging Face Transformers) | `openthai_asr_offline` | `pip install pythaiasr[torch]` |
| [OpenThai2.1 ASR Edge](https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205) (`iapp/OpenThai2.1-ASR-Edge-20261205`) | CPU; 33M FastConformer model on ONNX Runtime | `openthai_asr_edge` (TDT head), `openthai_asr_edge_ctc` (CTC head) | included in `pip install pythaiasr` |
| [OpenThai2.1 ASR Streaming](https://huggingface.co/iapp/OpenThai2.1-ASR-Streaming-20261202) (`iapp/OpenThai2.1-ASR-Streaming-20261202`) | live captions; 0.64B NeMo cache-aware streaming transducer | not available in PyThaiASR | see its [model card](https://huggingface.co/iapp/OpenThai2.1-ASR-Streaming-20261202#use) |

```python
from pythaiasr import asr, OpenThaiASREdge

print(asr("sample.wav", model="openthai_asr_edge"))     # downloads the onnx/ files (141 MB) on first use
print(asr("sample.wav", model="openthai_asr_offline"))  # needs pythaiasr[torch]; downloads 3.2 GB on first use

engine = OpenThaiASREdge(decoder="ctc", num_threads=4)  # the CTC head: one 117 MB graph, faster, a little less accurate
print(engine.transcribe("meeting.wav"))                 # audio longer than 300 s is cut at pauses
```

- **Edge** needs only numpy, soundfile and ONNX Runtime (no PyTorch, no NeMo). The files come from the `onnx/` folder
  of the model repository and are stored in `~/pythaiasr-data/openthai2.1-asr-edge-onnx/`. The output is Thai text
  without punctuation, with numbers written as words. With `return_timestamps=True`, the times are the positions of
  the decoded tokens at 80 ms resolution; the model card notes that timestamps were not tested.
- **Offline** runs through the Whisper path above with `language="th"` and `task="transcribe"`; the decoding settings
  stored in the model's `generation_config.json` (beam search) apply. Like the other Whisper models here, `asr()`
  reads the first 30 s of the audio; the model card has a script for longer recordings. `return_timestamps=True`
  returns the text with an empty `chunks` list for this model. With torchaudio 2.9 or later, reading an audio file
  needs `pip install torchcodec`; a numpy array works without it.
- **Streaming** needs NVIDIA NeMo and is not wrapped by PyThaiASR. Its model card explains the install and how to
  transcribe numpy arrays with `target_lang="th-TH"` (or `"th-mix"` to write English words in Latin letters).

**Licence:** the weights of all three models are released by iApp Technology under the
[OpenThai Community License 1.1](https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205/blob/main/LICENSE), not
under PyThaiASR's Apache-2.0 licence. They are open weights; the licence is not an OSI-approved open-source licence.
It allows anyone to use the models for research, teaching, personal use and testing, and allows commercial use by
individuals and organisations whose annual revenue, counted with their affiliates, is USD 10 million or less (for a
government body, public institution or non-profit, its annual budget or expenditure counts instead, whichever is
larger). Larger organisations need an Enterprise License from iApp before commercial use (contact on the model
cards). Read the licence before you use the models.

### Live Audio Streaming

Stream audio directly from your microphone/soundcard in real-time:

```python
from pythaiasr import stream_asr

# Streams audio in real-time using Typhoon ASR by default
for transcription in stream_asr():
    print(transcription, end=" ", flush=True)
    # Press Ctrl+C to stop
```

And examples/stream_example.py

### Real-Time Streaming from File or Microphone

```python
from pythaiasr import FastConformerRNNT, RealtimeStreamASR, stream_from_file, stream_from_mic

model = FastConformerRNNT(device="auto")
streamer = RealtimeStreamASR(model=model, step_sec=0.48)

# Simulate streaming from a pre-recorded audio file
stream_from_file(streamer, "sample.wav")

# Or stream live from microphone with sounddevice
# stream_from_mic(streamer)
```

### Speech Diarization (Who Spoke When)

Detect speaker turns and timestamps using ONNX (defaults to NVIDIA Nemotron-3 Diarization, also supports Pyannote Segmentation 3.0):

```python
from pythaiasr import diarize, segments_to_rttm

# NVIDIA Nemotron-3 Diarization (default: fast INT8 ONNX, up to 8 speakers)
segments = diarize("meeting.wav")
for seg in segments:
    print(f"[{seg['start']:.2f}s - {seg['end']:.2f}s] {seg['speaker']}")

# Pyannote Segmentation 3.0 (optional)
segments_pyannote = diarize("meeting.wav", model="pyannote_segmentation")

# Export to standard NIST RTTM format
rttm_str = segments_to_rttm(segments, uri="meeting")
print(rttm_str)
```

### Speech Diarization + ASR (`asr_diarize`)

Detect speakers and transcribe each speaker turn with ASR:

```python
from pythaiasr import asr_diarize

# Attributed transcription per speaker with Typhoon ASR and Nemotron Diarization (default)
turns = asr_diarize("meeting.wav", asr_model="typhoon_asr")
for turn in turns:
    print(f"[{turn['start']:.2f}s - {turn['end']:.2f}s] {turn['speaker']}: {turn['text']}")
```

See examples/diarize_example.py

```
============================================================
1. Speech Diarization (Who Spoke When)
============================================================
Processing: examples/../tests/test-diarize.wav ...
[  0.15s ->   1.82s] SPEAKER_00
[  1.95s ->   4.34s] SPEAKER_01
[  4.81s ->   6.45s] SPEAKER_00
[  6.81s ->   8.39s] SPEAKER_01

============================================================
2. Diarization + Speech Recognition (ASR Diarize)
============================================================
Transcribing turns with Typhoon ASR: examples/../tests/test-diarize.wav ...
[  0.15s ->   1.82s] SPEAKER_00: สวัสดีชาวโลกทุกท่าน
[  1.95s ->   4.34s] SPEAKER_01: แล้วระบบนี้ทํางานอย่างไร
[  4.81s ->   6.45s] SPEAKER_00: ใช้ปัญญาประดิษฐ์ในการทดสอบ
[  6.81s ->   8.39s] SPEAKER_01: ใช้งานได้ดีทีเดียว
```

### Forced alignment

Given audio and its transcript, `align` finds when each word and character is spoken. It uses the VISAI OpenSpeech
offline model's CTC head (a port of the forced alignment in
[visai-openspeech-inference-server](https://github.com/visai-ai/visai-openspeech-inference-server), Apache-2.0).
Run from the repository root:

```python
from pythaiasr import align

res = align("tests/test.wav", "และนี่ เป็นการทดสอบ เสียงภาษาไทย")
print(res["score"])  # 0 to 1: how well the transcript matches the audio
for w in res["words"]:
    print(f"{w['start']:5.2f} {w['end']:5.2f} {w['text']}")
#  0.00  0.24 และนี่
#  0.56  0.96 เป็นการทดสอบ
#  1.12  2.05 เสียงภาษาไทย
```

- The transcript is split into the model's tokens; the audio is cut into windows the way the inference server cuts
  them (up to 30 s each, cut at pauses; a last window under 4 s is re-cut together with the one before it), and one
  CTC Viterbi path over all windows places every token in order. (`asr` keeps its own long-form windowing.)
- `align` loads only what it needs: the tokenizer, the offline model's full encoder and its CTC log-probability
  head (no attention decoder, no CTC-only encoder). The engine is kept per `(model, device)`, separately from `asr`,
  and `align` is safe to call from several threads. The precision in the model name (`visai-openspeech-offline`,
  `-int8`, `-int4`) selects the encoder; the CTC head is always FP32. The streaming model has no full-context
  encoder, so alignment always uses the offline model.
- Input checks run before any ONNX graph is loaded or downloaded: missing packages, empty or punctuation-only text
  and empty audio are rejected before anything is fetched; the token, frame and memory checks need the tokenizer,
  so `spec.json` and `tokenizer.model` may be fetched first.
- The CTC head file is hashed every time it is loaded and must match the pinned SHA-256; a mismatching file is
  replaced from a verified copy (or alignment stops with an error), never loaded.
- On first use it downloads the CTC head `ctc_lp.fp32.onnx` (65 MB) next to the offline model files, from a pinned
  revision of `VISAI-AI/visai-openspeech-offline-flash-preview`, and checks its SHA-256 (local copies in the usual
  candidate folders are used first). The PyThaiNLP mirror could host the same file instead: pass its URL to
  `get_visai_openspeech_align_model_files(urls=...)`; the SHA-256 check still applies. The model files are licensed
  CC BY-SA 4.0 by their authors, separately from this library's Apache-2.0 code.
- Times are seconds from the start of the audio at 80 ms resolution. The CTC head marks a token with a short spike,
  so each token's span is stretched toward the next token's start by at most 0.1 s per character it writes; a longer
  pause stays a gap. Character times are each character's share of its token's span (Thai vowel and tone marks
  above or below a letter take that letter's time): good to about 0.1 s, for highlighting, cutting and search.
- `punct=False` (default) aligns the transcript without punctuation and symbols (apostrophes and hyphens between
  letters stay) and returns each of them as a zero-length point with `aligned: False`; `punct=True` aligns them as
  written. Write numbers, abbreviations and English terms the way the model writes them for the best result.
- Errors: `AlignError` (a `ValueError`) when the transcript or the audio is empty, the transcript has more tokens
  than the audio has 80 ms frames, has no alignment on this audio, or is too long to align in one pass (split the
  audio and its transcript); `ImportError` naming `pythaiasr[align]` when sentencepiece or protobuf is missing.

The result is a plain dict:

| Key | Value |
| --- | --- |
| `ok` | `True` |
| `score` | mean probability (0 to 1) the CTC head gives the transcript's tokens on their frames; low means the transcript and audio disagree |
| `frame_seconds`, `windows` | frame length (0.08 s) and number of audio windows |
| `tokens_aligned`, `tokens_unaligned` | tokens placed by the Viterbi path, and tokenized tokens left out of it (no CTC row; with `punct=True`, punctuation the CTC head does not write). With `punct=False` punctuation is removed before tokenization, so it is not counted here: it appears in `chars` with `aligned: False` |
| `words` (level `word`) | whitespace-separated chunks of the transcript: `text`, `char_start`, `char_end`, `start`, `end`, `aligned` (Thai written without spaces is one chunk per phrase) |
| `chars` (level `char`) | each non-space character: `char`, `index`, `start`, `end`, `aligned` |
| `tokens` (level `token`) | each model token: `text`, `char_start`, `char_end`, `start`, `end`, `aligned`, `score`; an empty span is the word-start marker |

Offsets (`char_start`, `char_end`, `index`) count Unicode code points of the given `text`.

### API

#### asr

```python
asr(
    data: Union[str, np.ndarray],
    model: str = _model_name,
    lm: bool = False,
    device: str = None,
    sampling_rate: int = 16_000,
    return_timestamps: Optional[Union[bool, str]] = None,
    timestamps: Optional[Union[bool, str]] = None,
)
```

- data: path of sound file or numpy array of the voice
- model: The ASR model (default: `typhoon_asr`)
- lm: Use language model (for wav2vec2 models with LM)
- device: device (`auto`, `cpu`, `cuda`)
- sampling_rate: The sample rate
- return_timestamps: Return timestamps dictionary (`True`, `"word"`, or `"char"`)
- timestamps: Alias for `return_timestamps`
- return: Thai text from ASR (`str`) or dictionary with `"text"`, `"chunks"`, and `"timestamps"` if `return_timestamps=True`

#### align

```python
align(
    data: Union[str, np.ndarray],
    text: str,
    model: str = "visai-openspeech-offline",
    sampling_rate: int = 16_000,
    levels: Union[str, tuple, list] = ("word", "char"),
    punct: bool = False,
    device: str = None,
)
```

- data: path of sound file or numpy array of the voice
- text: the transcript of the audio
- model: a VISAI OpenSpeech offline model name (default: `visai-openspeech-offline`)
- sampling_rate: The sample rate of `data` when it is an array
- levels: any of `"word"`, `"char"`, `"token"` (tuple, list, or comma separated string)
- punct: align punctuation and symbols as written (default `False`)
- device: device (`auto`, `cpu`, `cuda`)
- return: dictionary with `"score"`, `"words"`, `"chars"` and/or `"tokens"` (see [Forced alignment](#forced-alignment))

The same is available on the engine: `VisaiOpenSpeechOffline(...).align(data, text, ...)` (any mode; `mode="align"`
builds an alignment-only engine).

#### stream_asr

```python
stream_asr(
    model: str = _model_name,
    lm: bool = False,
    device: str = None,
    chunk_duration: float = None,
    sampling_rate: int = 16_000,
    return_timestamps: bool = False,
    timestamps: Optional[bool] = None,
)
```

- model: The ASR model (default: `typhoon_asr`)
- lm: Use language model (for wav2vec2 models with LM)
- device: device for running model
- chunk_duration: Duration of each audio chunk in seconds (default: 0.48s for Typhoon, 0.40s for VISAI Streaming, 0.56s for Nemotron & Pruksa-Stream, 0.64s for Paxa PoopeyASR, 5.0s for others)
- sampling_rate: The sample rate (default: 16000)
- return_timestamps: Yield dictionary with text and chunk timestamps (`True` or `False`)
- timestamps: Alias for `return_timestamps`
- yield: Thai text transcription (or dict with timestamp) from each audio chunk

**Options for model**
- *typhoon_asr* / *typhoon-asr-realtime* (default) - Typhoon FastConformer RNN-T ONNX model (offline & realtime)
- *typhoon_asr_edge* / *typhoon_asr_edge_int8* / *typhoon_asr_edge_fp32* - Typhoon ASR Edge FastConformer TDT+CTC ONNX models
- *typhoon_asr_edge_streaming* / *typhoon_asr_edge_streaming_int8* / *typhoon_asr_edge_streaming_int4* / *typhoon_asr_edge_streaming_fp32* - Typhoon ASR Edge Streaming ONNX models
- *typhoon_nemotron_asr* / *wannaphong/typhoon-asr-streaming-nemotron-0.6b-int4-onnx* - Typhoon Nemotron 3.5 Streaming ASR INT4 ONNX model
- *typhoon_nemotron_asr_fp32* / *wannaphong/typhoon-asr-streaming-nemotron-0.6b-fp32-onnx* - Typhoon Nemotron 3.5 Streaming ASR FP32 ONNX model
- *lomasub_open* / *pythainlp/pythaiasr-lomasub-open-onnx-int4* - Lomasub Open distilled Whisper INT4 ONNX model
- *lomasub_open_fp32* / *pythainlp/pythaiasr-lomasub-open-onnx* - Lomasub Open distilled Whisper FP32 ONNX model
- *visai_openspeech* / *visai_openspeech_offline* / *visai_openspeech_offline_fp32* / *visai_openspeech_offline_int8* / *visai_openspeech_offline_int4* (and `*_ctc*` variants) - VISAI OpenSpeech Offline Flash Preview ONNX models (decoder or CTC mode; also supports forced alignment via `align()`)
- *visai_openspeech_streaming* / *visai_openspeech_streaming_fp32* / *visai_openspeech_streaming_int8* / *visai_openspeech_streaming_int4* - VISAI OpenSpeech Streaming Flash Preview ONNX models
- *paxa_poopeyasr* / *paxa_poopeyasr_fp32* / *paxa_poopeyasr_int8* / *paxa_poopeyasr_int4* / *paxalabs/paxa-poopeyasr-50m* - Paxa PoopeyASR 50M ONNX models (Thai, English, Thai-English code-switching, Isan; offline & live streaming with syllable-level timestamps)
- *pruksa* / *pruksa_offline* / *geniustree/pruksa* - Genius-Tree Pruksa 618M Offline FastConformer-RNNT INT8 ONNX model (Thai, English, Thai-English code-switching, Isan; CC-BY-SA-4.0)
- *pruksa_stream* / *pruksa-stream* / *geniustree/pruksa-stream* - Genius-Tree Pruksa-Stream 619M 560ms FastConformer-RNNT INT8 ONNX model (Thai, English, Thai-English code-switching, Isan; offline & 560ms streaming; CC-BY-SA-4.0)
- *openthai_asr_edge* / *iapp/OpenThai2.1-ASR-Edge-20261205* (TDT head) / *openthai_asr_edge_ctc* (CTC head) - OpenThai2.1 ASR Edge 33M FastConformer ONNX model (CPU; open weights, OpenThai Community License 1.1)
- *openthai_asr_offline* / *iapp/OpenThai2.1-ASR-Offline-20261212* - OpenThai2.1 ASR Offline 809M Whisper model (open weights, OpenThai Community License 1.1; requires pythaiasr[torch])
- *airesearch/wav2vec2-large-xlsr-53-th* - AI RESEARCH - PyThaiNLP model (requires pythaiasr[torch])
- *wannaphong/wav2vec2-large-xlsr-53-th-cv8-newmm* - Thai Wav2Vec2 with CommonVoice V8 (newmm tokenizer) (requires pythaiasr[torch])
- *wannaphong/wav2vec2-large-xlsr-53-th-cv8-deepcut* - Thai Wav2Vec2 with CommonVoice V8 (deepcut tokenizer) (requires pythaiasr[torch])
- *biodatlab/whisper-small-th-combined* - Thai Whisper small model (requires pythaiasr[torch])
- *biodatlab/whisper-th-medium-combined* - Thai Whisper medium model (requires pythaiasr[torch])
- *biodatlab/whisper-th-large-combined* - Thai Whisper large model (requires pythaiasr[torch])
- *biodatlab/whisper-th-medium-timestamp* - Thai Whisper medium model with timestamp support (requires pythaiasr[torch])

You can read about models from the list:

- [*typhoon-ai/typhoon-asr-realtime* / *wannaphong/typhoon-asr-realtime-onnx* - Typhoon FastConformer RNN-T ONNX model](https://huggingface.co/wannaphong/typhoon-asr-realtime-onnx)
- [*wannaphong/typhoon-asr-streaming-nemotron-0.6b-int4-onnx* - Typhoon Nemotron 3.5 Streaming ASR INT4 ONNX model](https://huggingface.co/wannaphong/typhoon-asr-streaming-nemotron-0.6b-int4-onnx)
- [*wannaphong/typhoon-asr-streaming-nemotron-0.6b-fp32-onnx* - Typhoon Nemotron 3.5 Streaming ASR FP32 ONNX model](https://huggingface.co/wannaphong/typhoon-asr-streaming-nemotron-0.6b-fp32-onnx)
- [*pythainlp/pythaiasr-lomasub-open-onnx-int4* - Lomasub Open distilled Whisper INT4 ONNX model](https://huggingface.co/pythainlp/pythaiasr-lomasub-open-onnx-int4)
- [*pythainlp/pythaiasr-lomasub-open-onnx* - Lomasub Open distilled Whisper FP32 ONNX model](https://huggingface.co/pythainlp/pythaiasr-lomasub-open-onnx)
- [*pythainlp/pythaiasr-visai-openspeech-offline-flash-preview-onnx* (upstream: *VISAI-AI/visai-openspeech-offline-flash-preview*) - VISAI OpenSpeech Offline ONNX (FP32, INT8, INT4)](https://huggingface.co/pythainlp/pythaiasr-visai-openspeech-offline-flash-preview-onnx)
- [*pythainlp/pythaiasr-visai-openspeech-streaming-flash-preview-onnx* (upstream: *VISAI-AI/visai-openspeech-streaming-flash-preview*) - VISAI OpenSpeech Streaming ONNX (FP32, INT8, INT4)](https://huggingface.co/pythainlp/pythaiasr-visai-openspeech-streaming-flash-preview-onnx)
- [*pythainlp/pythaiasr-paxa-poopeyasr-50m-onnx* (upstream: *paxalabs/paxa-poopeyasr-50m*, [GitHub](https://github.com/paxalabs/paxa-poopeyasr)) - Paxa PoopeyASR 50M ONNX (FP32, INT8, INT4)](https://huggingface.co/pythainlp/pythaiasr-paxa-poopeyasr-50m-onnx)
- [*geniustree/pruksa* - Genius-Tree Pruksa 618M Offline FastConformer-RNNT INT8 ONNX (CC-BY-SA-4.0)](https://huggingface.co/geniustree/pruksa)
- [*geniustree/pruksa-stream* - Genius-Tree Pruksa-Stream 619M 560ms FastConformer-RNNT INT8 ONNX (CC-BY-SA-4.0)](https://huggingface.co/geniustree/pruksa-stream)
- [*iapp/OpenThai2.1-ASR-Edge-20261205* - OpenThai2.1 ASR Edge 33M FastConformer TDT+CTC, NeMo and ONNX (OpenThai Community License 1.1)](https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205)
- [*iapp/OpenThai2.1-ASR-Offline-20261212* - OpenThai2.1 ASR Offline 809M Whisper (OpenThai Community License 1.1)](https://huggingface.co/iapp/OpenThai2.1-ASR-Offline-20261212)
- [*airesearch/wav2vec2-large-xlsr-53-th* - AI RESEARCH - PyThaiNLP model](https://medium.com/airesearch-in-th/airesearch-in-th-3c1019a99cd)
- [*annaphong/wav2vec2-large-xlsr-53-th-cv8-newmm* - Thai Wav2Vec2 with CommonVoice V8 (newmm tokenizer) + language model](https://huggingface.co/wannaphong/wav2vec2-large-xlsr-53-th-cv8-newmm) 
- [*wannaphong/wav2vec2-large-xlsr-53-th-cv8-deepcut* - Thai Wav2Vec2 with CommonVoice V8 (deepcut tokenizer) + language model](https://huggingface.co/wannaphong/wav2vec2-large-xlsr-53-th-cv8-deepcut)
- [*biodatlab/whisper-small-th-combined* - Thai Whisper small model](https://huggingface.co/biodatlab/whisper-small-th-combined)
- [*biodatlab/whisper-th-medium-combined* - Thai Whisper medium model](https://huggingface.co/biodatlab/whisper-th-medium-combined)
- [*biodatlab/whisper-th-large-combined* - Thai Whisper large model](https://huggingface.co/biodatlab/whisper-th-large-combined)
- [*biodatlab/whisper-th-medium-timestamp* - Thai Whisper medium model with timestamp support](https://huggingface.co/biodatlab/whisper-th-medium-timestamp)
- [*joosthel/Nemotron-3-Diarization-ONNX* - NVIDIA Nemotron-3 Diarization ONNX model](https://huggingface.co/joosthel/Nemotron-3-Diarization-ONNX)

#### diarize

```python
diarize(
    data: Union[str, Path, np.ndarray],
    model: str = "nemotron-3-diarization",
    device: Optional[str] = None,
    precision: str = "int8",
    sampling_rate: int = 16_000,
    num_speakers: Optional[int] = None,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    onset: float = 0.5,
    offset: float = 0.5,
    min_duration_on: float = 0.3,
    min_duration_off: float = 0.5,
    backend: str = "onnx",
) -> List[Dict[str, Union[float, str]]]
```

- `data`: Audio file path or 1D numpy array of audio waveform.
- `model`: Diarization model identifier:
  - `"nemotron-3-diarization"` (default) / `"joosthel/Nemotron-3-Diarization-ONNX"` - NVIDIA Nemotron-3 Diarization (streaming cache, up to 8 speakers)
  - `"pyannote_segmentation"` - Pyannote Segmentation 3.0 ONNX
- `device`: Device to run inference on (`"auto"`, `"cpu"`, `"cuda"`).
- `precision`: Model precision for Nemotron (`"int8"` default, or `"fp32"`).
- `sampling_rate`: Audio sampling rate (default: 16000).
- `num_speakers`: Exact number of speakers if known.
- `onset`: Speech onset probability threshold (default: 0.5).
- `offset`: Speech offset probability threshold (default: 0.5).
- `min_duration_on`: Minimum speaker turn duration in seconds (default: 0.3).
- `min_duration_off`: Minimum silence duration to split turns in seconds (default: 0.5).
- `backend`: Diarization engine (`"onnx"` or `"sherpa-onnx"`, default: `"onnx"`).
- **Returns**: List of segments with `start`, `end`, and `speaker` keys.

#### asr_diarize

```python
asr_diarize(
    data: Union[str, Path, np.ndarray],
    asr_model: str = "typhoon_asr",
    diarize_model: str = "nemotron-3-diarization",
    device: Optional[str] = None,
    precision: str = "int8",
    sampling_rate: int = 16_000,
    lm: bool = False,
    num_speakers: Optional[int] = None,
    merge_same_speaker: bool = True,
    max_merge_gap: float = 0.5,
    backend: str = "onnx",
    **kwargs,
) -> List[Dict[str, Union[float, str]]]
```

- `data`: Audio file path or 1D numpy array of audio waveform.
- `asr_model`: The ASR model name (default: `"typhoon_asr"`).
- `diarize_model`: Diarization model name (default: `"nemotron-3-diarization"`, or `"pyannote_segmentation"`).
- `precision`: Model precision for Nemotron (`"int8"` default, or `"fp32"`).
- `merge_same_speaker`: Whether to merge adjacent speech turns from the same speaker (default: `True`).
- `max_merge_gap`: Maximum gap in seconds between same-speaker segments to merge (default: 0.5).
- `backend`: Diarization engine (`"onnx"` or `"sherpa-onnx"`, default: `"onnx"`).
- **Returns**: List of speaker turns with `start`, `end`, `speaker`, and `text` keys.

### Docker
To use this inside of Docker do the following:
```sh
docker build -t <Your Tag name> .
docker run docker run --entrypoint /bin/bash -it <Your Tag name>
```
You will then get access to a interactive shell environment where you can use python with all packages installed.
