# Training Cadence

Run from the repository root on Linux with Python 3.11+, CUDA, BF16-capable GPUs, PyTorch, FlashAttention 2, Transformers, Accelerate, safetensors, PyYAML, NumPy and SoundFile. The ASR backend needs qwen-asr. The default Omni training path also needs Triton, Ninja and a C++ compiler compatible with PyTorch. Keep Python assertions enabled. Each data-parallel rank holds its own model replica. A single GPU must fit the full speech/text backbone, trainable parameters, optimizer state and activations for its batch.

Use local Hugging Face model directories with safetensors, processor and tokenizer files. Obtain the original weights separately under their respective terms. The two backends use different audio token IDs and text layers. Select exactly one with `PYTHONPATH` in each process. Common modules live under `backends/common`.

## Prepare the inputs

Use a training-only JSONL produced by [trajectory preparation](../trajectories/prepare.py). Each row describes one interval in a mono 16 kHz file. For example, this row needs at least four seconds in `hello.wav` next to the manifest.

```json
{"sample_id":"hello-1","audio_path":"hello.wav","sample_rate":16000,"start_sample":0,"num_samples":64000,"source_language":"en","target_language":"zh","target_text":"你好。","writes":[[3,"你"],[6,"好"]],"eof_text":"。"}
```

Use unique, stable string IDs. Audio paths can be absolute or relative to the manifest. `writes` contains nonempty target increments at strictly increasing 1-based 400 ms ticks. The increments and final `eof_text` must concatenate exactly to the target, including any whitespace. Use raw schedules for adaptive, direct and fixed trajectories. The two external baselines already specify chunk boundaries. All methods apply deterministic missed-emission replay once. Split and deduplicate recordings before preparation. The launcher does not perform dataset selection or validation-set scoring.

## Optional 1.7B offline initialization

The 1.7B streaming experiment starts from a complete-audio translation checkpoint. If you already have a compatible checkpoint, skip this stage. Otherwise, the following example trains the text decoder and tied output head on complete audio and translation pairs from a local Qwen3-ASR-1.7B. This example uses the original offline model wrapper, collator and target-token loss with the two-epoch [offline configuration](../configs/offline.yaml). The reference global batch is 64 (eight clips on each of eight GPUs), with cosine decay to 10% of the initial learning rate. The portable trainer uses the Transformers sampler, which can change example order relative to the original length-bucketed sampler. The offline stage ignores `writes` and `eof_text` and also accepts rows without them.

```bash
export PYTHONPATH="$PWD/backends/1.7B"
python training/precompute.py --offline --size 1.7B \
  --model /models/Qwen3-ASR-1.7B --manifest train.jsonl \
  --output runs/init --train-world-size 1 --batch 1
torchrun --standalone --nproc-per-node=1 -m simulst.streaming.train \
  --config runs/init/train.yaml
```

The resulting BF16 initializer is `runs/init/offline/best`. Offline preprocessing only builds indices and resolves paths. Audio is read during training.

## Train the 1.7B streaming model

```bash
export PYTHONPATH="$PWD/backends/1.7B"
torchrun --standalone --nproc-per-node=1 training/precompute.py \
  --size 1.7B --model runs/init/offline/best --manifest train.jsonl \
  --output runs/small --batch 1
python -m simulst.streaming.train --config runs/small/train.yaml --check-only
torchrun --standalone --nproc-per-node=1 -m simulst.streaming.train \
  --config runs/small/train.yaml
```

The audio tower stays frozen. Training updates the decoder, tied embeddings and independent decision head. The terminal export in `runs/small/cadence/best` includes the model, processor, decision weights and stream settings.

## Train the 30B adapter

```bash
export PYTHONPATH="$PWD/backends/30B"
torchrun --standalone --nproc-per-node=1 training/precompute.py \
  --size 30B --model /models/Qwen3-Omni-30B-A3B-Instruct \
  --manifest train.jsonl --output runs/omni --batch 1
python -m simulst.streaming.train --config runs/omni/train.yaml --check-only
torchrun --standalone --nproc-per-node=1 -m simulst.streaming.train \
  --config runs/omni/train.yaml
```

Precomputation reads only the Omni audio tower into GPU memory. Training freezes the original Thinker and learns rank-16 LoRA weights on the attention Q/K/V/output projections plus the independent decision head. The packed expert backend builds a local PyTorch extension on first use. To use the slower sorted routing implementation, set `runtime.omni_expert_backend` to `sorted` in the generated YAML before training.

Use `runs/omni/cadence/best` as the adapter directory and supply the original Omni backbone separately at inference. Loading compares the backbone configuration and weight-index checksums, verifies that all shards are present and checks the adapter tensors and decision head. Keep the original backbone revision. Inference does not compare every byte of every backbone shard.

## Eight-GPU paper settings

Use the [paired manifests](reproduction.md#corpus-and-splits) to keep sampled offline translations separate from the selected streaming targets. The smaller examples above use the same file for both stages to test the pipeline.

Use the same bilingual training set for both sizes. The paper uses 83,058 clips (32,661 from FLORAS and 50,397 from WenetSpeech), 500 hours per direction. Reserve development and test recordings before building any training manifests. The commands use [paper.yaml](../configs/paper.yaml) with the corresponding model template. They assume eight visible GPUs on one host. Adjust the three input paths below.

```bash
ASR=/models/Qwen3-ASR-1.7B
OMNI=/models/Qwen3-Omni-30B-A3B-Instruct
OFFLINE=data/offline.jsonl
MANIFEST=data/adaptive.jsonl
export PYTHONPATH="$PWD/backends/1.7B"
python training/precompute.py --profile paper --offline --size 1.7B \
  --model "$ASR" --manifest "$OFFLINE" --output runs/paper-init
torchrun --standalone --nproc-per-node=8 -m simulst.streaming.train \
  --config runs/paper-init/train.yaml

for size in 1.7B 30B; do
  model=runs/paper-init/offline/best
  if [ "$size" = 30B ]; then model="$OMNI"; fi
  export PYTHONPATH="$PWD/backends/$size"
  torchrun --standalone --nproc-per-node=8 training/precompute.py \
    --profile paper --size "$size" --model "$model" --manifest "$MANIFEST" \
    --view write --output "runs/paper-$size"
  torchrun --standalone --nproc-per-node=8 -m simulst.streaming.train \
    --config "runs/paper-$size/train.yaml"
done
```

| Stage | Epochs | Clips/GPU | Global batch | Updates on the paper corpus |
| --- | ---: | ---: | ---: | ---: |
| 1.7B offline | 2 | 8 | 64 | 2,596 |
| 1.7B streaming | 1 | 2 | 16 | 5,192 |
| 30B streaming | 1 | 2 | 16 | 5,192 |

All three use seed 42, AdamW, a base learning rate of 1e-5, a 3% warmup and cosine decay. The 1.7B tied embeddings and vocabulary head use 5e-6. The streaming decision head uses 5e-6 for its pair of control rows and 3e-4 for its small network. The paper profile fixes eight **training** ranks regardless of how many workers produce the cache. It rejects batch and world-size overrides. For a smaller run, use the single-GPU commands above. The paper profile does not reconstruct the original corpus or its offline sampler order.

## Trajectory and view comparisons

For the trajectory comparison, prepare one manifest per method using the same scored clips, IDs, translations and order. See [Data preparation](data.md) for the LaBSE model required by the InfiniSST-style baseline. The following commands reuse the offline initializer above. Use the paper 1.7B streaming run as the adaptive condition.

```bash
export PYTHONPATH="$PWD/backends/1.7B"
LABSE=/models/LaBSE
for method in direct fixed hibiki infini; do
  extra=()
  if [ "$method" = infini ]; then extra=(--labse "$LABSE"); fi
  python -m trajectories.prepare data/scored.jsonl "data/$method.jsonl" \
    --trajectory "$method" "${extra[@]}"
  torchrun --standalone --nproc-per-node=8 training/precompute.py \
    --profile paper --size 1.7B --view write --model runs/paper-init/offline/best \
    --manifest "data/$method.jsonl" --output "runs/$method"
  torchrun --standalone --nproc-per-node=8 -m simulst.streaming.train \
    --config "runs/$method/train.yaml"
done
```

Keep one trajectory per streaming manifest. Missing `trajectory` means `adaptive` for legacy manifests. Adaptive, Direct Release and Fixed Spacing apply phrase grouping. Hibiki-style and InfiniSST-style already specify chunk boundaries and skip grouping. Only Hibiki-style can defer all text to the source-end turn. All five apply the same deterministic missed-write replay. Recompute views for each trajectory because the refreshed suffix depends on its WRITE boundaries. For the paper's trajectory comparison use the corresponding inference settings with `--bias 0`. Fixed Spacing changes the training trajectory. The inference setting `--reencode fixed` changes the acoustic window.

For the single-view comparison, reuse the adaptive cache and train a second model. Use the same initializer, seed, labels and attention mask as the dual-view run. The raw condition feeds incremental vectors to **both** branches. The write condition feeds refreshed speech to the lexical branch only.

```bash
export PYTHONPATH="$PWD/backends/1.7B"
torchrun --standalone --nproc-per-node=8 -m simulst.streaming.train \
  --config runs/paper-1.7B/train.yaml --view raw --name cadence-raw
```

For a single GPU use `runs/small/train.yaml` and one process. The flag `--view raw` or `--view write` on precomputation sets the default in the generated YAML. Either cache stores both views. The trainer flag overrides that default, and `--name` keeps outputs separate. Evaluate `cadence/best` and `cadence-raw/best` with both `--reencode write` and `--reencode off` at each of L1–L5, using identical controller settings. See [Inference](inference.md).

## Export and interruption recovery

The `best` directory always contains the **terminal update**. No held-out scores select a checkpoint. Compare `training_summary.json` across exports for the actual step, global batch and training profile. Streaming exports also record the trajectory and training view in `stream_config.json`. The checkpoint label identifies a step even when periodic saves are disabled.

Periodic training checkpoints are optional. For example, start a new experiment and, only if interrupted, resume it from its latest complete checkpoint using the same command and settings.

```bash
export PYTHONPATH="$PWD/backends/1.7B"
torchrun --standalone --nproc-per-node=1 -m simulst.streaming.train \
  --config runs/small/train.yaml --name restartable --save-steps 500
# After an interruption, replace 500 with your latest complete step.
torchrun --standalone --nproc-per-node=1 -m simulst.streaming.train \
  --config runs/small/train.yaml --name restartable --save-steps 500 \
  --resume-from-checkpoint runs/small/restartable/checkpoint-500
```

Use trusted local checkpoints only. Each save keeps the trainable tensors, optimizer, scheduler, trainer state and per-rank random states. Budget disk space for every save. An interrupted save lacks `complete.json`. Keep the same configuration, paths, initializer, software, audio and prepared files. The loader checks the run identity and file sizes. The original audio bytes are not fingerprinted. Recovery is limited to unfinished runs before the terminal step. Do not distribute optimizer checkpoints or private run directories. The exported model is separate.

## Optional controller training

See the [controller subset IDs](reproduction.md#corpus-and-splits) and the [onset label generator](evaluation.md#extract-the-common-speech-mask-from-audio). Use the supplied trees for the original early-release rule. Fitting from a new checkpoint can change the decisions.

These predictors are fitted separately after streaming training. Use only training recordings. Reserve disjoint recordings for validation and testing. The examples below refit the predictors on your own data. Different labels, parent checkpoints or audio subsets will change the learned parameters.

**Speech onset.** Use the 1.7B precomputation directory. Supply a JSONL file such as `{"sample_id":"clip-1","speech":[0.0,0.3,0.95]}` with one probability per complete 400 ms block, in order. This example covers three full blocks. Omit the short final block. To match the label convention, average speech posteriors over frames whose centers fall inside each block. Include nonspeech in the training subset. The script checks the cached acoustic features, fits a 24-unit head on CPU and reloads the result through the inference loader.

```bash
python training/onset.py --run runs/small --labels onset.jsonl \
  --output runs/onset.safetensors
```

**Early release.** Start a new shell in the GPU environment without a backend on `PYTHONPATH`. Use one 1.7B parent checkpoint with early commitments disabled. Split the training manifest by source language, keeping its paths valid. The collector needs the clip ID, source language and audio fields. With `--vad-dir`, install [FireRedVAD](inference.md#prepare-the-activity-signal) in that environment. Alternatively, remove `--vad-dir` and supply an `active` array of causal booleans for each clip, including its last partial block. These flags are distinct from the continuous speech labels used to fit the onset head.

```bash
for lang in en zh; do
  python -m training.early_release collect "train-${lang}.jsonl" \
    --source "$lang" --checkpoint runs/small/cadence/best \
    --onset runs/onset.safetensors --vad-dir models/Stream-VAD \
    --output "runs/candidates-${lang}.jsonl"
done
python -m pip install scikit-learn==1.9.1
OMP_NUM_THREADS=4 python -m training.early_release fit \
  runs/candidates-en.jsonl runs/candidates-zh.jsonl \
  --output runs/early-release.json.gz
```

At each eligible READ, the collector records features available at that instant. The next WRITE supplies agreement and timing targets for training only. Use enough varied clips to include matching and nonmatching candidates. The fit command trains three histogram gradient boosting ensembles, checks their exported predictions against scikit-learn and saves numeric trees. Pass the two outputs to `--onset` and `--trees` during [inference](inference.md).

## Scaling and verification

- The streaming reference templates use one epoch, eight ranks, two examples per rank and one accumulation step, for a global batch of 16. The single-GPU examples use a smaller batch for a first run. Use the paper profile above to lock the reference training parameters. To run fewer ranks, use `--accumulation` to adjust the effective batch. In the portable profile the generated training world size defaults to the number of cache workers. Override with `--train-world-size` when those differ.
- Use a new output directory per preparation. Training also expects a new experiment subdirectory. Precomputation writes a normalized JSONL, byte offsets, raw and WRITE acoustic views and `train.yaml`. Two BF16 views at width 2048 and roughly 13 vectors per second consume about 366 MiB per audio hour plus filesystem overhead. Each clip uses its own archive.
- The raw branch supervises the decision at each tick. In dual-view training the lexical branch recomputes only the recent suffix of already available speech at WRITE. The tree mask keeps earlier decision positions isolated from that refreshed suffix. Each packed sequence must fit 8192 positions. Long examples raise errors instead of being silently truncated.
- `--check-only` verifies the streaming index binding and model and prepared-file checksums. Each archive's checksum and WRITE boundaries are validated when training reads it. The cached views are a snapshot. Rerun precomputation after changing source audio, labels, encoders or feature code. The input audio files are not re-read during streaming training.
- For synthetic checks in the training environment, run the following commands without downloading weights.

```bash
for size in 1.7B 30B; do
  PYTHONPATH="backends/$size" python -m simulst.streaming.tick_vote
  PYTHONPATH="backends/$size" python training/test_views.py
done
PYTHONPATH=backends/1.7B python training/test_resume.py
```
