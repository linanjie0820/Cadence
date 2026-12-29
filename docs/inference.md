# Streaming inference

Start in the repository root with the [GPU environment](../README.md#gpu-environment). Each process loads one backend on the first visible CUDA device. Set `CUDA_VISIBLE_DEVICES` to select that device. Use a fresh session for each recording.

## Checkpoints

Use the final streaming export from the [training guide](training.md). Both model sizes need `decision.json` and `decision.safetensors` in the checkpoint directory.

- **1.7B** loads its complete model, tokenizer and processor from `--checkpoint`.
- **30B** loads `omni_lora.json` and `omni_lora.safetensors` from `--checkpoint`. Pass the original Qwen3-Omni-30B-A3B-Instruct directory to `--base`. Use the same backbone revision as training.

The paper configuration also uses two separately fitted predictors. The speech onset head (`--onset`) helps recognize the start of speech. It accepts a PyTorch state with `width`, `params`, `m` and `g`, or a 24-unit safetensors head with `m`, `g` and the two linear layers in [activity.py](../inference/activity.py). The early-release ensemble (`--trees`) scores a candidate token before WRITE. Supply a JSON or gzipped JSON file with `agree`, `reward` and `future` entries, optionally under `models`. See [preview.py](../inference/preview.py) for the feature order and tree format. The streaming trainer does not fit these two predictors.

See [controller training](training.md#optional-controller-training) to fit both predictors on your own data.

## Prepare the activity signal

Use 16 kHz audio. The file reader averages stereo channels and delivers 6,400 mono samples per step, with a possibly shorter final block. Activity flags inform the controller without splitting the recording or removing silence.

Install the activity dependencies alongside a compatible PyTorch installation. A separate environment also works when you pass precomputed flags to the translator. In that environment install PyTorch first. Use the checkout on the module path without installing its pinned PyTorch build over the Cadence training environment.

```bash
git clone https://github.com/FireRedTeam/FireRedVAD.git ../FireRedVAD
export FIRERED="$(cd ../FireRedVAD && pwd)"
export PYTHONPATH="$FIRERED${PYTHONPATH:+:$PYTHONPATH}"
python -m pip install -r requirements-vad.txt
python scripts/check_env.py vad
python scripts/check_env.py mask
```

Download [Stream-VAD](https://huggingface.co/FireRedTeam/FireRedVAD/tree/main/Stream-VAD) with `cmvn.ark` and `model.pth.tar` under `models/Stream-VAD/`. Use `--vad-dir models/Stream-VAD` in the translator or prepare flags below. The data preparation tool uses the offline model for segmentation. [PWR evaluation](evaluation.md#extract-the-common-speech-mask-from-audio) uses a separate offline ONNX frame mask. Neither can be substituted for the causal flags.

To generate a short English recording locally with eSpeak NG and SoX, run the optional commands below. The output tests the pipeline and has no benchmark reference.

```bash
mkdir -p runs
espeak-ng -v en-us -s 145 -w runs/source.wav "The book I bought yesterday finally arrived this morning."
sox runs/source.wav -r 16000 -c 1 speech.wav
```

```bash
mkdir -p runs
python -m inference.vad \
  --audio speech.wav --vad-dir models/Stream-VAD --output runs/flags.json
```

The file contains one JSON boolean per audio block in time order. Each flag is computed using only the audio delivered so far. Use the same audio and flags in all comparisons.

## Translate one recording

With only a locally trained checkpoint and the flags, run the following example in the Cadence GPU environment.

```bash
python -m inference.translate --size 1.7B --checkpoint runs/small/cadence/best \
  --source en --audio speech.wav --flags runs/flags.json \
  --activity-only --no-early-release --output runs/demo-1.7b.jsonl
```

This demonstration admits speech on an active block once at least three of the last four blocks are active. It omits early commitments. To run with the paper controller, replace `--activity-only --no-early-release` with the two predictor paths, as in this 30B example.

```bash
python -m inference.translate --size 30B --checkpoint runs/omni/cadence/best \
  --base /models/Qwen3-Omni-30B-A3B-Instruct --source en \
  --audio speech.wav --flags runs/flags.json --level L3 \
  --onset models/w24.pt --trees models/early-release.json.gz \
  --output runs/omni-l3.jsonl
```

Use `--source zh` for Mandarin to English. Set `--sample-id` to match the evaluation reference if it differs from the audio filename stem. The output path must be new. Omit it to write one JSON line to standard output.

## Controls

| Level | L1 | L2 | L3 (default) | L4 | L5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial WRITE bias | 2.0 | 0.5 | −0.25 | −0.875 | −1.3125 |

A higher bias favors earlier writes. Use either `--level L1` through `--level L5` or `--bias 0` for the uncalibrated trajectory comparison. The bias acts on the incremental decision before any replay.

| Replay setting | Behavior after a WRITE decision |
| --- | --- |
| `--reencode write` | Jointly encode the pending speech, capped at 20 blocks (8 s). Skip replay for a single block. |
| `--reencode fixed` | Use up to five recent acoustic blocks (2 s) as context. Replace only pending cache entries in that window. |
| `--reencode off` | Generate from the incremental representation. |

The fixed replay window is independent of the fixed spacing option used to construct training trajectories. All modes preserve committed text. To measure early release separately, pass `--no-early-release` **with** `--trees` to score candidates without displaying them. Omitting the trees also skips scoring.

For the optional 30B single-stream acceleration path on an SM80 GPU, build the two libraries locally and add `--accelerated` to the 30B command.

```bash
make -C inference/accelerated CUDA_HOME=/usr/local/cuda
```

## Stream from Python

The command-line frontend uses the same session interface. With the example arguments above, this minimal driver prints newly committed text as each block arrives. Replace the two iterators with synchronized mono float32 audio and causal activity flags for a live source.

```python
import json
import torch
from inference.translate import arguments, audio_blocks, setup

args = arguments()  # pass --flags when running this driver
flags = json.loads(args.flags.read_text(encoding="utf-8"))
session = setup(args)
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    for pcm, voiced in zip(audio_blocks(args.audio), flags, strict=True):
        print(session.push(pcm, voiced), end="", flush=True)
    print(session.finish(), flush=True)
```

Call `finish()` once at end of stream. Each update contains only new text, including any leading whitespace. Concatenating the updates reconstructs the final translation.

## Output and timing

The CLI stores `prediction`, per-action counts and a list of nonempty `events`. Each event has source time `t` in **milliseconds**, a text increment and its action (`EARLY`, `WRITE` or `EOF`). The record duration and `processing_s` use **seconds**. See [Evaluation](evaluation.md) for references, speech masks and scoring.

`processing_s` includes synchronized model steps and the final flush. It excludes checkpoint loading, input I/O and activity detection. The reported RTF divides this time by source duration. It includes first-call overhead. Use the paired benchmark below for warm-up and comparison.

## Decoder details

The stream opens on an active block when the onset head scores at least 0.90 or at least three of the last four blocks are active. The decision rule accumulates evidence for a WRITE. It relaxes negative bias after 12 active blocks, increases the bias after 16 and forces a WRITE by the twentieth active block. The 20-block **replay** cap bounds the uncommitted acoustic history. It counts consecutive audio blocks, including silence. See [policy.py](../inference/policy.py).

Candidate reranking uses a decoder lookahead on already available speech. The English-output lexical guard limits unlikely continuations. Repetition checks can stop or trim a generation. A preview may commit one token and bind it to the next internal generation. Turning off WRITE replay keeps the preview scorer in place. See [session.py](../inference/session.py), [lookahead.py](../inference/lookahead.py), [lexicon.py](../inference/lexicon.py) and [repetition.py](../inference/repetition.py).

## Paired efficiency benchmark

Prepare a JSONL manifest in a fixed order, one line per complete recording. Use source audio paths and causal flags relative to the manifest or absolute paths. Replace the example identifiers with the same IDs used for evaluation. To compute activity online instead, omit `flags` and pass `--vad-dir models/Stream-VAD`. File I/O and activity detection stay outside the timer.

```json
{"subset":"mcif_en2zh","sample_id":"talk1","source_language":"en","audio_path":"talk1.wav","flags":"talk1.json"}
```

The full command requires 21 MCIF, 10 RealSI-Long English, 10 RealSI-Long Mandarin and 16 BSTC recordings. See [the setting keys](evaluation.md#score-all-four-settings). Use one stream on one GPU and a new output directory per model. The accelerated 30B path requires SM80 and the local build above. If you run the portable 30B path, record that difference.

```bash
for size in 1.7B 30B; do
  extra=()
  if [ "$size" = 30B ]; then
    extra=(--base models/Qwen3-Omni-30B-A3B-Instruct --accelerated)
  fi
  CUDA_VISIBLE_DEVICES=0 python -m inference.benchmark \
    --size "$size" --checkpoint "models/Cadence-$size" "${extra[@]}" \
    --onset models/w24.pt --trees models/early-release.json.gz \
    --manifest data/bench.jsonl --output "runs/timing-$size"
done
```

For a quick check, add `--demo --levels L3 --warmup-chunks 2` to allow a small manifest. The summary records this setting. Compare the full benchmark only with full runs on equivalent hardware.

At each level the runner discards two warm-ups of 72 blocks, Mandarin with WRITE replay and English without it. It then resets the session for every recording and replay condition, alternating execution order across recordings. Early release stays enabled. Timed steps include the synchronized model call and final flush. The runner writes `<level>/<mode>/<subset>.jsonl` and a `summary.json` per model. Aggregate RTF divides total processing time by total source duration. Maximum RTF is the largest recording-level ratio. Relative overhead is 100 times the ratio of aggregate RTF with replay to aggregate RTF without replay, minus 100. Verify that both modes cover the same inputs before comparing runs.
