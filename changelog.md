# Changelog

All notable changes to PyThaiASR will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.6.2] - 2026-12-14

### Added
- Add OpenThai2.1 ASR Edge and Offline models (PR #29).

## [2.6.1] - 2026-12-11

### Added
- Support for Genius-Tree Pruksa and Pruksa-Stream ONNX INT8 models (PR #28).

### Changed
- Updated tests and streaming example.

## [2.6.0] - 2026-12-09

### Added
- Support for VISAI OpenSpeech models (PR #26).
- Forced alignment support (`align`) for VISAI OpenSpeech, including CTC head verification and punctuation-only text prechecks (PR #27).
- Support for `paxa_poopeyasr` model.
- Documentation updates for new models and forced alignment.

## [2.5.0] - 2026-12-07

### Added
- Support for Typhoon ASR Edge model.

## [2.4.0] - 2026-12-07

### Changed
- Release bump for PyThaiASR 2.4.0.

## [2.3.0] - 2026-10-04

### Added
- Support for `typhoon-asr-streaming-nemotron` model (PR #25).

## [2.2.0] - 2026-09-25

### Added
- Nemotron-3 Diarization ONNX support (PR #24).
- Added `pythaiasr_timestamps_diarize.ipynb` notebook.

### Changed
- Updated `README.md` with diarization and timestamp examples.

## [2.1.0] - 2026-09-14

### Added
- Speech Diarization + ASR (`asr_diarize`) support (PR #22).
- Timestamp output support for ASR (PR #23).
- Added `convert_typhoon_asr_realtime_nemo2onnx.ipynb` notebook and updated `typhoon_asr_example.py`.

## [2.0.0] - 2026-09-12

### Added
- Thai Whisper models support with tests (PR #17).
- Live audio streaming support with `stream_asr` function (PR #20).
- Typhoon ASR real-time streaming support (PR #21).
- Colab notebook links and updated `README.md`.

## [1.3.0] - 2023-03-19

### Changed
- Updated `README.md`.

## [1.2.0] - 2022-10-16

### Added
- Wav2Vec2 mode support (PR #10).

## [1.1.2] - 2022-08-11

### Changed
- Maintenance release v1.1.2.

## [1.1.1] - 2022-08-11

### Changed
- Maintenance release v1.1.1.

## [1.1.0] - 2022-08-11

### Changed
- Release v1.1.0.

## [1.0.1] - 2022-08-11

### Changed
- Maintenance release v1.0.1.

## [1.0.0] - 2022-08-11

### Added
- Language model (`lm`) installation support.

## [0.3] - 2022-03-15

### Changed
- Updated `setup.py`.

## [0.2] - 2021-09-06

### Added
- Initial public release of PyThaiASR.
