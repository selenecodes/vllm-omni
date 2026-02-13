# IndexTTS-2 Offline Inference

Zero-shot voice cloning TTS with optional emotion control, powered by [IndexTeam/IndexTTS-2](https://huggingface.co/IndexTeam/IndexTTS-2).

## Prerequisites

```bash
pip install indextts soundfile
```

## Download Model

```bash
huggingface-cli download IndexTeam/IndexTTS-2 --local-dir checkpoints/IndexTTS-2
```

## Usage

### Basic voice cloning

```bash
python end2end.py \
  --model checkpoints/IndexTTS-2 \
  --ref-audio reference.wav \
  --text "Hello, this is a voice cloning test."
```

### With emotion control

```bash
python end2end.py \
  --model checkpoints/IndexTTS-2 \
  --ref-audio reference.wav \
  --text "I am so excited about this!" \
  --emo-text "excited and happy" \
  --emo-alpha 0.8
```

### Batch inference

```bash
python end2end.py \
  --model checkpoints/IndexTTS-2 \
  --ref-audio reference.wav \
  --use-batch-sample
```

### Custom stage config

```bash
python end2end.py \
  --model checkpoints/IndexTTS-2 \
  --ref-audio reference.wav \
  --text "Custom configuration test." \
  --stage-configs-path path/to/index_tts2.yaml
```

## Output

WAV files are saved to `output_audio/` (configurable via `--output-dir`). Sample rate is 24 kHz.
