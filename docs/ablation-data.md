# Comparing training trajectories

Generate the five treatments from **one frozen scored manifest**, in the same row order. Keep each clip's ID, audio slice and selected wording unchanged. Train separate models from the same offline initialization. Build a fresh streaming cache for each manifest because the speech views depend on the write times.

```sh
python -m trajectories.prepare scored.jsonl adaptive.jsonl --trajectory adaptive
python -m trajectories.prepare scored.jsonl direct.jsonl --trajectory direct
python -m trajectories.prepare scored.jsonl fixed.jsonl --trajectory fixed
python -m trajectories.prepare scored.jsonl hibiki.jsonl --trajectory hibiki
python -m trajectories.prepare scored.jsonl infini.jsonl --trajectory infini --labse "$LABSE" --device cuda:0
python -m trajectories.audit adaptive.jsonl direct.jsonl fixed.jsonl hibiki.jsonl infini.jsonl
```

The first three commands require NumPy. Hibiki also needs `regex` when NFC normalization combines characters across turns. For InfiniSST use PyTorch, Transformers, `simalign==0.4` and `jieba==0.42.1`. Point `LABSE` at a local [pvl/labse_bert](https://huggingface.co/pvl/labse_bert/tree/64aecfed3a09108bbdc9fcfcba7447f36a2a34c7) checkpoint and tokenizer. The default alignment device is CPU. The paper used GPUs.

## Which transformations apply?

| `trajectory` | Word timing | Final text-only turn | Cadence grouping |
| --- | --- | --- | --- |
| `adaptive` | Contextual readiness with queue catch-up coefficient 0.09 | Accelerated overflow rule | Yes |
| `direct` | Emit at the same contextual readiness | Same split as adaptive | Yes |
| `fixed` | Same two rates, support gates and projection, catch-up coefficient 0 | Same split as adaptive | Yes |
| `hibiki` | Smoothed teacher peak, running maximum, then add two seconds | All units strictly after the clip | No |
| `infini` | SimAlign links followed by chunk merging | Empty | No |

All five variants use 400 ms input blocks and the same deterministic delayed-history augmentation. `ref_trajectory.pack` applies the first-write-preserving grouping only to the three contextual schedules. `replay` starts from that result. A missing `trajectory` field defaults to `adaptive` for legacy manifests. Keep the field in new files. These are **training** labels. The inference-time early-release switch and WRITE bias are separate controls.

### Hibiki-style

This text-only adaptation of [Hibiki](https://proceedings.mlr.press/v267/labiausse25a.html) uses the first maximum increase in per-token prefix scores for each target unit. The five-word smoother is the reconstruction used for the Cadence experiments. It reads the original times once. With up to two other units on each side, compute the sum of positive time increments across the neighbours divided by their index span. If an interior peak exceeds every neighbour by more than one quarter of this mean, replace it with the midpoint of its immediate neighbours. Apply a running maximum, add two seconds and route overflow before rounding up to ticks. A short clip can have `writes=[]` and the entire translation in `eof_text`.

### InfiniSST-style

This adaptation follows [InfiniSST](https://aclanthology.org/2025.findings-acl.157/) on the shared Cadence clock. Teacher scores are validated alongside each original translation. SimAlign supplies fresh sentence-level links using LaBSE layer 8, BPE tokens and intersection matching. English uses whitespace boundaries. Mandarin uses the original source word clock and Jieba on the target side. Split only at complete paired units. Overlength sentence pairs are recursively bisected on both sides at a 510-token budget.

The latest linked source word licenses each target. Anchor the sentence end to the final source word, fill missing links from the next anchor and apply a running maximum. Round to audio ticks, then merge **consecutive blocks including silent ticks**, releasing each group at its last available tick. The first update can move. `infini_multiplier` records the group width for that clip.

For the one training epoch, a CPU PyTorch permutation with seed 42 establishes the shuffled order. NumPy `RandomState(42)` draws one integer uniformly from 1 through 12 per adjacent pair in that order. A final singleton gets its own draw for odd-sized custom corpora. Prepare the full ordered split in one invocation. Reordering or preparing shards independently changes the assignment.

## Audit before training

`trajectories.audit` compares IDs, order, language pairs, resolved audio paths, sample ranges and canonical target text. It checks that the contextual schedules share an EOF suffix. The summary counts updates before and after delayed-history augmentation. It pools gaps of more than six ticks between consecutive nonempty writes within each clip. Initial waits and the separate final flush are excluded. These training-label counts differ from output continuity metrics evaluated on test recordings.

For the alignment tools, install [requirements-alignment.txt](../requirements-alignment.txt) after the student dependencies, then run `python scripts/check_env.py alignment`. Point `LABSE` to the local [pvl/labse_bert](https://huggingface.co/pvl/labse_bert) model.
