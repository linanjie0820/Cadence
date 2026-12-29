# Reproducing Cadence

## Assets and versions

Run commands from the repository root. Save the exact software environment and the revision of each locally downloaded checkpoint with each run. The code release is version **0.2.0**. [Models](../README.md#models) lists the pending Cadence downloads. Training and model redistribution are separate steps.

```text
models/
  Cadence-1.7B/   decision.json, decision.safetensors, processor, tokenizer, full model shards
  Cadence-30B/    decision.json, decision.safetensors, omni_lora.json, omni_lora.safetensors
  Qwen3-Omni-30B-A3B-Instruct/    original backbone and processor
  Stream-VAD/     causal activity detector
  w24.pt
  early-release.json.gz
```

For the paper software supplement, extract the shared trees without unpacking other files. These are needed only for preview scoring. They do not contain the onset head.

```bash
mkdir -p models
python - <<'PY'
import hashlib, zipfile
from pathlib import Path
with zipfile.ZipFile("Cadence-software.zip") as archive:
    trees = archive.read("early-release.json.gz")
if hashlib.sha256(trees).hexdigest() != "5be5d18b311d0b18d52f5cb1049141fc498c96561518db66afda6b755193f581":
    raise ValueError("Different controller version")
with Path("models/early-release.json.gz").open("xb") as out:
    out.write(trees)
PY
```

The matching `Cadence-results.zip` has SHA-256 `d5e34bf7c00d086076ec5ca791383d72c18ee8caf0b6e23e48913dcf699e3c64`. See [archive verification](evaluation.md#check-the-paper-supplement). Both ZIP files are separate supplements. For self-trained checkpoints, keep the training YAML, model revision, dependency snapshot and checksums together. Public checkpoint hashes will accompany the download links.

## Corpus and splits

[train.tsv](../splits/train.tsv) fixes slice order, language, source recording ID, sample ID and 16 kHz sample bounds for 83,058 examples. FLORAS supplies 32,661 English slices and WenetSpeech supplies 50,397 Mandarin slices. Each row covers the half-open interval from `start_sample` to `start_sample + num_samples`. The index contains no speech or transcripts. Its SHA-256 with LF line endings is `bffe9c97f1853537a05df79b051f27de92c714a31f7c1e5b63cbd5c21af480ed`.

Acquire both corpora under their terms. Supply original recordings decoded to mono 16 kHz **without trimming silence**. Use the FLORAS shard and row key or the WenetSpeech audio ID matching the second column of the index. Create `data/recordings.jsonl`, one object per original recording. Paths can be absolute or relative to the manifest.

```json
{"recording_id":"train-00000-of-1500-00000000","audio_path":"en/train-00000-of-1500-00000000.wav"}
```

```bash
python scripts/splits.py
python scripts/splits.py --recordings data/recordings.jsonl --check-audio --output data/slices.jsonl
python -m trajectories.audio data/slices.jsonl data/aligned.jsonl --asr "$ASR" --aligner "$ALIGNER" --lid "$LID"
```

The index preserves the selected intervals. The [raw audio recipe](data.md) describes VAD merging and high-confidence WenetSpeech segmentation for a new corpus. Preserve whole recordings when splitting new data. Check sample rates, offsets and ID coverage before fitting any model. The index cannot recover reference translations or guarantee identical teacher outputs across runtimes.

[dev.tsv](../splits/dev.tsv) contains 32 recordings disjoint from training by recording ID. Each direction has 12 calibration and four validation recordings. The split labels come from the archived selection. The same five initial WRITE biases are used for both sizes and both directions. To bind a manifest containing these recordings, run the following.

```bash
python scripts/splits.py --index splits/dev.tsv --recordings data/recordings.jsonl --check-audio --output data/dev.jsonl
```

Follow [teacher generation and scoring](data.md#optional-gpu-pipeline-from-aligned-transcripts). Use the same scored rows for all [trajectory variants](ablation-data.md). For the paper run, the offline initializer used sampled translations. Streaming supervision used the selected translations, which differed on 59,600 of the 83,058 clips. Pair them before training.

```bash
python -m trajectories.pair data/candidates.jsonl data/adaptive.jsonl data/offline.jsonl
python scripts/splits.py --subset parent --select data/adaptive.jsonl --output data/controller-parent.jsonl
python scripts/splits.py --subset fit --select data/adaptive.jsonl --output data/controller-fit.jsonl
```

The `controller` column marks the 1,654 training clips used for the earlier model and the 1,309 of these used to fit the early-release predictor. Both `fit` and `other` belong to the parent subset. They are **training** examples. For a new corpus use your own disjoint fitting and validation sets. Missing selected IDs stop the command. Reusing the supplement trees avoids the need to fit that predictor again.

## Experiment map

| Question | Fixed inputs | What to change |
| --- | --- | --- |
| Main comparison | Same 57 complete recordings and references | Decode 1.7B and 30B at each of L1 through L5. Keep WRITE replay and early release enabled. |
| Training trajectories | Same clips, selected targets, offline initializer, 1.7B architecture and `--bias 0` | Train separate `infini`, `hibiki`, `direct`, `fixed` and `adaptive` models. These are trajectory adaptations on Cadence. |
| Early release | Same 1.7B checkpoint, `--bias 0 --reencode write` and trees | For direct, fixed and adaptive, repeat with `--no-early-release` while still supplying `--trees`. |
| Re-encoding | Same audio, model size, controller and L1 through L5 | Cross training `--view write` and `--view raw` with inference `--reencode write` and `--reencode off`. The fixed 2 s replay window is a separate decoder control. |
| Efficiency | One stream per GPU, same input order and flags | [Paired benchmark](inference.md#paired-efficiency-benchmark) with both model sizes, five levels and both replay states. |

Use [Training](training.md) for commands and [Evaluation](evaluation.md) for aligned quality, latency and continuity. Average the four test settings equally. Fixed WRITE bias does not force equal lag. Report actual latency with the scores. Aggregate RTF is duration-weighted.

## External comparisons

The result archive covers 17 external configurations. This repository provides Cadence decoding and verifies archived measurements. To generate new external predictions, use the upstream implementations and convert the committed text events to the format in [Evaluation](evaluation.md). Keep the complete recording and source timeline intact.

| System | Configuration in the comparison |
| --- | --- |
| [LIVoice-Simul](https://huggingface.co/tencent/LIVoice-Simul-4B) | 4B intermediate text with 640, 1,280, 1,920 or 2,560 ms chunks |
| [SimulS2ST-Omni](https://huggingface.co/HA-SA-ki/SimulS2ST-Omni) | 3B speech-to-text with 1 s chunks and multipliers 1 through 5 |
| [Hy-SimulMT](https://huggingface.co/tencent/Hy-SimulMT-30B-A3B) | 1,600 ms initial input, then 800 or 1,600 ms |
| Confucius4 [R2T2](https://huggingface.co/netease-youdao/Confucius4-R2T2) + [T3PO](https://huggingface.co/netease-youdao/Confucius4-T3PO) | Retain zero or one uncommitted ASR token in each of the low, native and high modes |
