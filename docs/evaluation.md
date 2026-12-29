# Evaluation

Run from the repository root with Python 3.11+. Use one corpus, direction, checkpoint and decoding configuration per run. Keep all transcripts, aligned segments and model inputs with your authorized local data. This guide covers new Cadence runs and checks on archived comparisons. It does not launch the 17 external baseline configurations.

## Check the paper supplement

Obtain `Cadence-results.zip` separately. The SHA-256 of the archive used for verification is `d5e34bf7c00d086076ec5ca791383d72c18ee8caf0b6e23e48913dcf699e3c64`.

```bash
python -m pip install numpy
python evaluation/paper/verify.py --archive Cadence-results.zip
```

Run with assertions enabled. The script checks 108 main points and 1,140 timings, reconstructs continuity from anonymous interval statistics, checks the timing replay and calibration, and verifies 90 paired intervals using 10,000 bootstrap draws. Look for `All checks passed.` This uses stored measurements without decoding audio, extracting VAD masks or loading quality models.

## Check a synthetic recording

```bash
python -m pip install 'numpy>=1.26' 'omnisteval==0.1.10' 'sacrebleu>=2.5.1' 'PyYAML>=6'
python -m unittest discover -s evaluation
python evaluation/score.py evaluation/example/events.jsonl --references evaluation/example/refs.jsonl --target zh --save-aligned example-aligned.jsonl
```

Expected results are two visible updates, a gap of 3.2 s, RTF 0.25, LongYAAL 0.75 s, TTFT 0.8 s and BLEU 100 within floating-point precision. Omitting references gives event and available runtime measurements only. Use fresh paths for generated files.

## Extract the common speech mask from audio

The evaluation mask uses **offline** [FireRedVAD](https://github.com/FireRedTeam/FireRedVAD). Use it only after decoding. The 400 ms causal inference flags and the merged speech segments used in data preparation cannot substitute for this mask.

Use a separate environment with PyTorch, a checkout of FireRedVAD, and its ONNX files `cmvn.ark` and `fireredvad_vad.onnx`. Set `FIRERED` to the checkout and `VAD_MODELS` to the directory containing these files.

```bash
python -m pip install -r requirements-eval.txt
export PYTHONPATH="$FIRERED${PYTHONPATH:+:$PYTHONPATH}"
python -c 'from fireredvad.core.audio_feat import AudioFeat; import soundfile, onnxruntime'
python evaluation/vad.py --audio speech.wav --sample-id demo --model-dir "$VAD_MODELS" --output vad.jsonl
python evaluation/score.py predictions.jsonl --vad vad.jsonl
```

Use a local speech recording and the prediction from [inference](inference.md) with that exact ID. For a non-null PWR the recording must have active speech. A 6 s recording has 598 flags. If ONNX Runtime and PyTorch need separate environments, install `numpy soundfile kaldiio==2.18.1 kaldi-native-fbank==1.15` alongside PyTorch and FireRedVAD in the frontend environment and `numpy onnxruntime` in the second. Add `--onnx-python /path/to/second/bin/python` to the VAD command. The processes exchange binary features through pipes.

For multiple recordings replace `--audio speech.wav --sample-id demo` with `--manifest audio.jsonl`. Each line describes the exact interval passed to inference. Relative paths use the manifest directory. The start defaults to zero and the length defaults to the remainder of the file. Use 16 kHz audio. Stereo input is averaged to mono in float32. Keep the resulting signal identical across methods.

```json
{"sample_id":"demo","audio_path":"speech.wav","start_sample":0,"num_samples":96000}
```

The script rounds normalized samples to signed PCM16, uses FireRedVAD's 80-dimensional AudioFeat frontend and runs the offline VAD on the CPU in consecutive blocks of at most 30,000 frames. A frame is active when its float32 posterior is at least 0.4. There is no segment smoothing. The mask contains one integer per complete 25 ms frame, with 10 ms hops and first centre at 12.5 ms. Reuse the same file for every system.

For **training clips only**, use the same frontend to obtain [onset labels](training.md#optional-controller-training). Each value is the mean unthresholded probability for frame centres in a complete 400 ms block. The trailing partial block is excluded. The training manifest must contain the same sample IDs and audio intervals as the cached training views. Never fit this head on evaluation recordings.

```bash
python evaluation/vad.py --manifest runs/small/prepared/train.jsonl --model-dir "$VAD_MODELS" --onset-output onset.jsonl
```

## Prepare reference sentences

Keep human references out of decoding. Supply a JSONL row per recording as in [refs.jsonl](../evaluation/example/refs.jsonl). Sentence times are in milliseconds relative to the beginning of the decoded interval. Include the source transcript and translation. Sentence onsets must increase strictly and each sentence must fit within the recording. The optional `num_samples` field on the recording is checked against the prediction.

```json
{"sample_id":"demo","segments":[{"offset_ms":0,"duration_ms":1000,"source":"Hello.","reference":"你好。"}]}
```

For each dataset, convert a YAML sequence of `wav`, `offset` and `duration` in **seconds** and two parallel UTF-8 text files with one sentence per line. The default ID is the file stem. Pass `--ids ids.json` with a JSON object such as `{"talk.wav":"demo"}` to override it. No fuzzy ID matching or sentence dropping is used.

```bash
python evaluation/references.py --segments audio-segments.yaml --source en.txt --reference zh.txt --output refs.jsonl
```

For Chinese-to-English runs reverse the source and reference files. Use the same original test split and sentence boundaries for every method.

## Score all four settings

Prepare one shared `data/<setting>/refs.jsonl` and `data/<setting>/vad.jsonl` per setting. Place predictions in `runs/<method>/<setting>/predictions.jsonl`. The method directory identifies one system and operating point, such as `small-L2`. Every prediction needs a unique string `sample_id`, `duration` in seconds, `prediction`, and ordered append-only `events` with `t` in source milliseconds and `text`. Supply one or more JSON or JSONL paths to score.py. Include `processing_s` for RTF.

| Setting directory | Target | Recordings | Reference sentences |
| --- | --- | ---: | ---: |
| mcif_en2zh | zh | 21 | 919 |
| realsi_long_en2zh | zh | 10 | 346 |
| realsi_long_zh2en | en | 10 | 431 |
| bstc_dev_zh2en | en | 16 | 956 |

```bash
set -e
run=runs/small-L2
settings="mcif_en2zh realsi_long_en2zh realsi_long_zh2en bstc_dev_zh2en"
for setting in $settings; do
  dir="$run/$setting"
  python evaluation/score.py "$dir/predictions.jsonl" --vad "data/$setting/vad.jsonl" \
    --references "data/$setting/refs.jsonl" --target "${setting: -2}" \
    --save-aligned "$dir/aligned.jsonl" --output "$dir/scores.json"
done
```

The adapter uses [OmniSTEval 0.1.10](https://github.com/pe-trik/OmniSTEval) alignment and long-form YAAL on the 16 kHz source clock. English uses whitespace-delimited words timestamped at their last character, Mandarin uses non-whitespace characters. References use the same whitespace convention. No extra Moses pass is applied. The end of the audio and event times are rounded to integer samples before comparison. TTFT includes the first emission for every nonempty segment, even if negative or at the final flush. LongYAAL excludes emissions at the end of the recording. Empty segments remain in corpus quality metrics. [SacreBLEU](https://github.com/mjpost/sacrebleu) uses `zh` or `13a` tokenization.

If OmniSTEval drops a leading punctuation sequence, the adapter restores it to the first aligned segment only when all remaining units and timestamps match exactly. It records `restored_prefix_units`. Any other change stops scoring with the recording ID. Review sentence boundaries manually if required. To rerun with reviewed boundaries, replace `--references ...` with `--aligned reviewed.jsonl` and use fresh output paths. Supply one row per sentence, keeping all sentences, including empty predictions. For an emitted string “——你好。” an example is

```json
{"id":"demo","offset_ms":0,"source_length":1000,"source":"Hello.","reference":"你好。","prediction":"——你好。"}
```

The script verifies every predicted unit against the original events, derives its timestamp, recomputes latency, and rejects stale supplied timings. Verify the reviewed segmentation against the original references. Full-corpus parity with the archived benchmark adapter depends on the original inputs, model revisions and preprocessing.

Gap P95 measures elapsed times between consecutive alphanumeric updates after merging simultaneous emissions. PWR counts active frames above 240 per gap, including the initial and final waits, and divides the total excess by all active frames. A centre exactly on an update belongs to the wait ending there. Both measures are averaged over recordings. An undefined result is null and excluded from the corresponding standalone mean. Inspect the reported counts. Aggregate RTF divides summed processing time by summed duration.

## Add neural quality scores and aggregate

Run each model in a compatible environment using the upstream project's installation instructions. Reuse `run` and `settings` from the previous shell block. Use [COMET](https://github.com/Unbabel/COMET) with [WMT22 COMET-DA](https://huggingface.co/Unbabel/wmt22-comet-da), [BLEURT](https://github.com/google-research/bleurt) with [BLEURT-20](https://storage.googleapis.com/bleurt-oss-21/BLEURT-20.zip), and the upstream [MetricX](https://github.com/google-research/metricx) module with [MetricX-24 Hybrid XXL](https://huggingface.co/google/metricx-24-hybrid-xxl-v2p6-bfloat16). Set `COMET` to the checkpoint file and `BLEURT` to the extracted model directory. Check model input length limits on your data. COMET is multiplied by 100. Lower MetricX indicates fewer errors.

```bash
for setting in $settings; do
  dir="$run/$setting"
  python evaluation/quality.py "$dir/aligned.jsonl" --comet "$COMET" --gpus 1 --output "$dir/COMET.json"
done

for setting in $settings; do
  dir="$run/$setting"
  python evaluation/quality.py "$dir/aligned.jsonl" --bleurt "$BLEURT" --output "$dir/BLEURT.json"
done

for setting in $settings; do
  dir="$run/$setting"
  python evaluation/quality.py "$dir/aligned.jsonl" --export-metricx "$dir/mx-input.jsonl"
  python -m metricx24.predict --tokenizer google/mt5-xl \
    --model_name_or_path google/metricx-24-hybrid-xxl-v2p6-bfloat16 \
    --max_input_length 1536 --batch_size 1 \
    --input_file "$dir/mx-input.jsonl" --output_file "$dir/mx-output.jsonl"
  python evaluation/quality.py "$dir/aligned.jsonl" --metricx-output "$dir/mx-output.jsonl" --output "$dir/MetricX.json"
done

python evaluation/aggregate.py --paper "$run" > report.json
```

Pass several run directories together to check that their reference sentences, recording IDs and speech masks match. Each report must cover all four settings with a defined PWR and Gap P95 for every recording, consistent settings and exactly one score per aligned segment for each neural metric. The aggregator checks aligned-file digests and recomputes corpus BLEU, latency and continuity means using the saved data. Use the same SacreBLEU version for scoring and aggregation. The macro result averages the four setting scores equally. Omit `--paper` only for smaller four-setting tests where the official counts do not apply. Matching counts alone cannot establish dataset identity.

