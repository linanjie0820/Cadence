# Adaptive Trajectory Synthesis

Cadence labels each training clip with the text available at each 400 ms audio step and a final flush. The same code handles English to Mandarin and Mandarin to English. Scoring and scheduling use the full training example offline. Streaming inference needs neither the teacher nor these annotations.

## Try the scheduler on CPU

Run from the repository root with Python 3.10+ and NumPy. Keep Python assertions enabled.

```sh
python -X utf8 -m trajectories.example --output scored.jsonl
python -m trajectories.prepare scored.jsonl train.jsonl
python -m unittest discover -s trajectories
```

The first command prints the controlled illustration from the paper and writes a new fixture file. It uses hand-set scores and a placeholder `example.wav`. The second command requires no audio and writes the manifest consumed by `training.precompute`. For actual training, supply scored rows for your own recordings. The example's first two words become available at 1.32 s. Rounding up puts “The book” at tick 4. The six raw updates occupy ticks 4, 5, 6, 8, 9 and 10. Grouping retains only ticks 4, 6 and 10.

## Scored input

For the five experimental trajectory variants and paired checks, see [Comparing training trajectories](ablation-data.md). The default is `--trajectory adaptive`.

Each UTF-8 JSONL line contains one object. Files may mix directions. Use seconds relative to the beginning of the clip for all times. Character offsets count Python Unicode code points in the original strings. Character and token spans are zero-based and half-open.

| Field | Meaning |
| --- | --- |
| `sample_id` | Unique, stable nonempty string. Seeds delayed-history simulation and teacher sampling. |
| `audio_path` | Path to a mono 16 kHz recording, absolute or relative to the input manifest. Relative paths are rebased when writing to another directory. |
| `start_sample`, `num_samples` | Zero-based offset into that file (default 0) and positive clip length in samples. |
| `duration`, `sample_rate` | Clip duration within 20 ms of `num_samples / 16000` and rate (default 16000). |
| `language` | Source language, exactly `English` or `Chinese`. |
| `text`, `translation` | Source transcript and the exact selected translation, including internal spaces and punctuation. |
| `source_words` | Ordered objects with `char_start`, `char_end` in `text` and nondecreasing `end` in seconds. Tied ends are allowed. |
| `target_words` | Ordered units with `text` and a nonempty list `scored_token_indices`. Include `char_start` and `char_end` in `translation` to enforce the matching-number constraint. |
| `sentences` | Objects with `source_start_char`, `source_end_char`, `token_start`, `token_end`. Token spans index the full teacher output sequence. |
| `prefix_scores` | Nested numeric array or a path to a single NumPy `.npy` matrix relative to this JSONL file. |

For `S` source words and `T` target units the matrix shape is `(S + 1, T)`. Prefix 0 is the empty source. Prefix `i` ends at `source_words[i - 1]["char_end"]`. Each cell sums **natural log probabilities** of the unit's scored tokens, conditioning each token on that source prefix and all earlier tokens of the same fixed translation. The scheduler divides by the scored token count. Supply unnormalized sums. When the wording changes, recompute the whole matrix.

Target unit strings must concatenate to the translation exactly. Merge adjacent lexical words when one token spans them. Scored indices must increase strictly across all units. Explicit spaces inserted between independently generated English sentences remain in the forced history and are excluded from scored indices. An optional `peak_source_index` on each target unit checks that the first maximum score gain agrees with the attached matrix.

## Training output

Source words must be nonoverlapping and ordered, and their final prefix must cover the full transcript. Only whitespace may be omitted between spans. The same coverage rule applies to sentence source spans. Every target token within a sentence must have exactly one owner. Connector indices fill the gaps between sentence token ranges. The teacher checks native byte boundaries, forbids hidden EOS and special IDs and requires inserted connectors to be whitespace.

For Cadence, the converter stores raw writes so that the training loader can apply grouping and delayed history once. For the example, the single line is shown here with extra whitespace for readability.

```json
{
  "sample_id": "example",
  "audio_path": "example.wav",
  "start_sample": 0,
  "num_samples": 64000,
  "sample_rate": 16000,
  "source_language": "zh",
  "target_language": "en",
  "target_text": "The book I bought yesterday finally arrived this morning.",
  "writes": [[4, "The book"], [5, " I bought"], [6, " yesterday"], [8, " finally"], [9, " arrived this"], [10, " morning."]],
  "eof_text": "",
  "trajectory": "adaptive"
}
```

Each pair gives a **one-based** tick and a text increment. Tick `k` sees through sample `min(6400 * k, num_samples)` exclusive. The last block can be short. The separate source-end turn releases `eof_text`. Concatenating all increments and that suffix recovers `target_text`, the stripped, NFC-normalized translation.

To inspect scheduling decisions for an inline matrix, run the following from the same directory.

```python
import json
from trajectories.ref_trajectory import prepare

with open("scored.jsonl", encoding="utf-8") as stream:
    row = json.loads(next(stream))
trace = prepare(row, row["prefix_scores"], row["num_samples"], row["sample_id"])
for stage in ("support", "times", "eof_from", "raw", "grouped", "emitted", "masked", "actions"):
    print(stage, trace[stage])
```

The scheduler aligns each sentence to source word ends with a monotone dynamic program. It estimates queueing delay at two speeds, checks that accelerated emissions have sufficient support, and moves eligible overflow to the final flush. The first write stays in place during grouping. Delayed-history simulation can then defer a release. Ticks in `masked` still have a WRITE action target while the teacher withholds text from the history until catch-up.

## Optional GPU pipeline from recordings

See [Corpus and splits](reproduction.md#corpus-and-splits) to use the paired training slice index and the [activity setup](inference.md#prepare-the-activity-signal) for the FireRedVAD checkout. The recording selection instructions below apply to new corpora.

For already selected clips, provide one row per audio slice. The command reads the exact sample interval without VAD or merging. `sample_id` must be unique per clip. `recording_id` identifies its parent recording and is retained through training preparation. The 2 s minimum and transcript checks still apply.

```jsonl
{"sample_id":"a-01","recording_id":"a","source_language":"en","audio_path":"audio/a.wav","start_sample":16000,"num_samples":96000}
```

```sh
python -m trajectories.audio slices.jsonl aligned.jsonl --asr "$ASR" --aligner "$ALIGNER"
```

For ready-made timestamps, skip to the next section. Otherwise create `recordings.jsonl` with one recording per line. Each recording needs a unique `sample_id`, a source language and a path to audio. Examples below use local 16 kHz mono PCM_16 WAV files. Relative paths resolve from the input manifest's directory.

```jsonl
{"sample_id":"talk-01","language":"English","audio_path":"audio/talk-01.wav"}
{"sample_id":"talk-02","language":"Chinese","audio_path":"audio/talk-02.wav"}
```

For the English language filter, install `fasttext-wheel==0.9.2` with `numpy<2` and set `LID` to the local `lid.176.bin` model. For the student and aligner use the [GPU setup](../README.md#gpu-environment). Use a CUDA environment with PyTorch, `soundfile`, `qwen-asr` and the FireRedVAD Python package (`from fireredvad import FireRedVad, FireRedVadConfig`). Point `VAD` to the FireRedVAD checkpoint's `VAD` directory, `ASR` to Qwen3-ASR-1.7B and `ALIGNER` to Qwen3-ForcedAligner-0.6B. Add `--lid "$LID"` with the path to `lid.176.bin` to enable the experimental English language identification filter.

```sh
python -m trajectories.audio recordings.jsonl aligned.jsonl \
    --vad "$VAD" --asr "$ASR" --aligner "$ALIGNER"
```

- **Speech intervals.** For recordings without `segments`, the command runs FireRedVAD with its default detection settings. It merges adjacent intervals up to 5 s apart when the combined duration, including silence, stays within 64 s. It retains the original recording and writes sample offsets. Clip IDs append a six-digit index to the recording ID.
- **WenetSpeech.** For a Chinese recording, optionally include its original WenetSpeech `segments` array and use its `aid` as `sample_id`. Each segment needs `sid`, `begin_time`, `end_time`, `subsets`, `confidence` and `text`. This path bypasses VAD, accepts nonoverlapping L segments with confidence at least 0.95 and nonempty text, and breaks merging at rejected segments. Clip IDs combine recording and first/last segment IDs. Use a 16 kHz mono file readable by SoundFile. Omit `--vad` if every recording uses this path.
- **Transcripts and timestamps.** Clips shorter than 2 s are discarded. Qwen3-ASR runs greedy decoding in the specified language with the forced aligner. The original transcript supplies punctuation through exact lexical matching. Rejected alignments and speech-rate failures are logged to stderr. English accepts 100–250 aligned words per minute. Chinese accepts 60–450 units per minute, counting Han characters and ASCII alphanumeric runs, with at least one Han character per three Latin letters.
- **Differences from the training run.** The experiments used FireRedVAD on FLORAS and high-confidence metadata on WenetSpeech. VAD on other Mandarin recordings is a convenience option. This command runs VAD on CPU and ASR one clip at a time on the first visible GPU, with SDPA by default. Use `--attention flash_attention_2` with FlashAttention installed for the original attention backend. The original jobs batched clips across GPUs and enabled fastText for English. This command computes VAD boundaries in samples and clips up to 1 ms of rounding at file end. Batching, attention and rounding can change individual results.

Supply licensed recordings and model weights separately. Corpus acquisition, conversion to 16 kHz, corpus sampling, deduplication and split construction remain external. Keep recordings disjoint across training and evaluation.

## Optional GPU pipeline from aligned transcripts

Start with `aligned.jsonl` containing the clip metadata through `text` in the table above plus `timestamps`, a list of objects with `text`, `start`, `end`. Their text must cover the transcript in order, punctuation included, ignoring whitespace. For example, a timestamp can be `{"text":"hello","start":0.12,"end":0.57}`.

Use a separate Linux CUDA environment with PyTorch, Transformers, NumPy, `regex`, `pysbd==0.3.4`, system ICU (`libicuuc`), and vLLM with flat prompt log probabilities. Install [requirements-teacher.txt](../requirements-teacher.txt) separately from the student stack and run `python scripts/check_env.py teacher`. The experimental vLLM build was `0.23.0+cu129`. The script uses one GPU, bfloat16 and an 8192-token context. Set the shell variables below to local model directories. `HY` is Tencent Hy-MT2-30B-A3B, `QE` is Google's MetricX-24 Hybrid XL v2p6 bfloat16, `MT5` is its mT5 tokenizer and `ASR` is the Qwen3-ASR-1.7B tokenizer directory.

```sh
python -m trajectories.teacher generate aligned.jsonl candidates.jsonl --model "$HY" --skip-rejected
python -m trajectories.teacher select candidates.jsonl selected.jsonl --model "$HY" \
    --metricx "$QE" --metricx-tokenizer "$MT5" --student "$ASR"
python -m trajectories.teacher score selected.jsonl scored.jsonl --model "$HY" --skip-rejected
python -m trajectories.prepare scored.jsonl train.jsonl
python -m trajectories.pair candidates.jsonl train.jsonl offline.jsonl
```

1. `generate` maps ICU lexical words to ASR times, splits sentences with PySBD (ICU fallback), samples a translation at temperature 0.7 and requests a greedy alternative. It keeps native teacher token IDs.
2. `select` screens the greedy alternative for changes in numbers, negation, entities and other consistency checks. Its reference-free MetricX error must be at most 4 and no worse than the sampled translation. After reconstruction the student token count including the turn terminator must remain between 70% and 122% of the original and at most 2048. Rejected rewrites fall back to the sampled wording.
3. `score` forces the selected IDs after every rendered source prefix and stores summed float32 log scores. To use sampled translations alone, give this command `candidates.jsonl` directly. To use your own selected translations, provide the scored-input schema without `prefix_scores`, adding `target_ids` (native Hy-MT2 IDs, no EOS) and `connector_token_indices` for inserted separators. Use the same tokenizer throughout.
4. `prepare` checks shapes, timing, token ownership and reconstruction before writing the training JSONL.

5. `pair` exports the original sampled wording from `candidates.jsonl` for precisely the IDs retained in `train.jsonl`, in streaming-manifest order. Use `offline.jsonl` for offline training and `train.jsonl` for streaming training. The offline manifest omits streaming writes. The join checks recording IDs, language direction and sample intervals before writing. Keep `candidates.jsonl` separate from the selected translations.

Use distinct input and output paths. A successful conversion replaces the destination. By default `generate` and `score` log known teacher rejections to stderr and continue. Use `--strict` to stop on the first rejection. Malformed inputs, unexpected model errors and empty outputs still stop conversion. Split large teacher jobs by recording and concatenate accepted rows in the same order before assigning InfiniSST multipliers. This release processes clips sequentially and stores scores inline. The experiments used sharded workers and binary score storage, so batching and numeric results can vary across environments.
