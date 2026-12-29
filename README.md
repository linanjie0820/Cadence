# Cadence

**Learning Write Boundaries for Simultaneous Translation of Unbounded Speech**

Cadence translates between English and Mandarin while speech arrives in 400 ms chunks. A learned policy decides when to write. At a WRITE, the speech encoder revisits the pending span so that later speech can refine earlier representations before the decoder generates text. The decoder keeps the history of preceding writes.

This repository contains the training trajectory builder, 1.7B and 30B training backends, streaming decoder, evaluation tools and reproducibility checks. The commands below start in the repository root.

| Goal | Start here |
| --- | --- |
| Try a translation | [Models](#models) · [GPU environment](#gpu-environment) · [Translate a recording](#translate-a-recording) |
| Train Cadence | [Corpus and splits](docs/reproduction.md#corpus-and-splits) · [Data preparation](docs/data.md) · [Training](docs/training.md) |
| Check the experiments | [Reproduction guide](docs/reproduction.md) · [Evaluation](docs/evaluation.md) · [Inference and timing](docs/inference.md) |

## Quick start

Use Python 3.11 and NumPy to inspect the example from Figure 1. This check runs on CPU without downloading models or audio.

```bash
python -m pip install -r requirements-cpu.txt
python scripts/smoke.py
```

In the example, the five words in *The book I bought yesterday* are ready at 1.32 s. The training reader groups them into two writes, *The book* at 1.60 s and *I bought yesterday* at 2.40 s. The intermediate JSONL retains the ungrouped updates. See [how to inspect the trace](docs/data.md#try-the-scheduler-on-cpu). The synthetic example has no playable audio.

## Models

The code ships separately from the weights. The **Download** column is reserved for the Cadence releases. Until the links are added, use a local export from [training](docs/training.md).

| Asset | Download | Expected local location | Required companion |
| --- | --- | --- | --- |
| Cadence 1.7B | Pending | `models/Cadence-1.7B/` | Complete streaming export including processor, tokenizer and decision head |
| Cadence 30B | Pending | `models/Cadence-30B/` | Adapter and decision head, plus [Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) |
| Speech onset head | Pending | `models/w24.pt` | Shared by both sizes |
| Early release trees | Pending | `models/early-release.json.gz` | Also in the paper software supplement |

Both exports must contain `decision.json` and `decision.safetensors`. The 30B directory also needs `omni_lora.json` and `omni_lora.safetensors`. For 1.7B training, start from [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B). A base Qwen checkpoint by itself cannot make Cadence WRITE decisions. See [asset checks](docs/reproduction.md#assets-and-versions) and the [controller recipe](docs/training.md#optional-controller-training).

## GPU environment

Use Linux, Python 3.11, a BF16-capable NVIDIA GPU and a CUDA toolchain compatible with PyTorch. This example uses CUDA 12.4. Install FlashAttention after PyTorch. Use a dedicated environment for the teacher and separate environments for neural scorers.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools
python -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
python scripts/check_env.py gpu
```

For causal speech activity, follow the [FireRedVAD setup](docs/inference.md#prepare-the-activity-signal). The simplest option is to generate `runs/flags.json` once for the recording and reuse it. The evaluation mask is computed separately.

## Translate a recording

Prepare a 16 kHz English WAV file named `speech.wav` and its [activity flags](docs/inference.md#prepare-the-activity-signal). Run the following with the paths in the model table. Each output must be a new file.

```bash
mkdir -p runs
python -m inference.translate --size 1.7B --checkpoint models/Cadence-1.7B \
  --source en --audio speech.wav --sample-id demo --flags runs/flags.json \
  --onset models/w24.pt --trees models/early-release.json.gz --level L3 \
  --output runs/demo.jsonl
python -c 'import json; print(json.load(open("runs/demo.jsonl", encoding="utf8"))["prediction"])'
```

Use `--source zh` for Mandarin input. With only a locally trained model, replace both predictor arguments with `--activity-only --no-early-release` for a functional check. For a 30B example, live audio, latency controls and the cache policy, see [Streaming inference](docs/inference.md).

## Reproduce the experiments

1. [Bind the public corpus IDs](docs/reproduction.md#corpus-and-splits) or supply your own audio. [Transcribe, timestamp and score translations](docs/data.md), then [build the five trajectory variants](docs/ablation-data.md).
2. [Train and export](docs/training.md) the two model sizes. The guide separates one-GPU examples from eight-GPU settings and describes checkpoint recovery.
3. [Run the controlled comparisons](docs/reproduction.md#experiment-map) and the [paired efficiency benchmark](docs/inference.md#paired-efficiency-benchmark).
4. [Score new predictions](docs/evaluation.md) with timed references, a common speech mask and the four quality scorers. If you have the anonymous results supplement, verify the archived measurements directly with `python evaluation/paper/verify.py --archive Cadence-results.zip`.

## Citation and license

See [CITATION.bib](CITATION.bib) for the manuscript title. The Cadence code is released under the [Apache License 2.0](LICENSE). Obtain corpora, third-party checkpoints and dependencies under their respective terms. The model download entries above do not grant rights to redistribute any base model or dataset.

The trajectory construction builds on [Hibiki](https://proceedings.mlr.press/v267/labiausse25a.html) and [InfiniSST](https://aclanthology.org/2025.findings-acl.157/). Evaluation uses [OmniSTEval](https://github.com/pe-trik/OmniSTEval), SacreBLEU, COMET, MetricX and BLEURT.
