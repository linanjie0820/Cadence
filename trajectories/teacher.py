"""Generate, select or teacher-force English/Mandarin translations on a GPU."""

import argparse
import json
import os
import sys
from pathlib import Path
import unicodedata

from trajectories import scoring
from trajectories.prepare import convert
from trajectories.ref_trajectory import LANGUAGES, validate_structure


def direction(row):
    return "2".join(LANGUAGES[row["language"]])


def choose(row, metricx, tokenizer, pieces, segmenter, student):
    from trajectories import generation, selection

    candidates = row.pop("alternatives")
    if not candidates:
        return row
    pairs = []
    for item in candidates:
        s = row["sentences"][item["j"]]
        pairs.extend((s["source_text"], t) for t in (s["translation"], item["text"]))
    values = selection.score(pairs, *metricx)
    edits = {}
    for i, item in enumerate(candidates):
        base, other = values[2 * i : 2 * i + 2]
        if base is None or other is None or other > min(4.0, base):
            continue
        j = item["j"]
        original = row["sentences"][j]["translation"]
        a, b = [
            unicodedata.normalize("NFKC", t).strip() for t in (original, item["text"])
        ]
        if not selection.screen(direction(row), a, b):
            edits[str(j)] = item
    if not edits:
        return row
    try:
        new = generation.rebuild(
            row, direction(row), edits, tokenizer, pieces, segmenter
        )

        # Include the student's end-of-turn token in the length budget.
        def length(r):
            text = unicodedata.normalize("NFC", r["translation"].strip())
            return 1 + len(student.encode(text, add_special_tokens=False))

        before, after = length(row), length(new)
        if 0.70 * before <= after <= min(2048, 1.22 * before):
            # A rewritten reference must fit every prompt, including the last prefix.
            ends = [0] + [w["char_end"] for w in row["source_words"]]
            for _ in scoring.score_batches(
                tokenizer, direction(row), row["text"], ends, new["target_ids"]
            ):
                pass
            return new
    except scoring.Reject:
        pass  # Keep the unmodified sample when an alternative fails reconstruction.
    return row


def check_ids(row, tok, stops=(), pieces=None):
    """Check the exact forced history, including teacher-specific end markers."""
    ids = row["target_ids"]
    forbidden = set(stops) | set(getattr(tok, "all_special_ids", ()))
    forbidden.add(getattr(tok, "eos_token_id", None))
    if not isinstance(ids, list) or any(
        type(i) is not int
        or i < 0
        or i in forbidden
        or (pieces is not None and i not in pieces.vocab)
        for i in ids
    ):
        raise ValueError("Expected native target IDs without EOS or special tokens")
    if (
        not ids
        or tok.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        != row["translation"]
    ):
        raise ValueError("Teacher IDs do not decode to the selected translation")
    scored = [i for w in row["target_words"] for i in w["scored_token_indices"]]
    indices = row.get("connector_token_indices", [])
    if (
        not isinstance(indices, list)
        or any(type(i) is not int or not 0 < i < len(ids) - 1 for i in indices)
        or indices != sorted(set(indices))
    ):
        raise ValueError("Invalid connector indices")
    connectors = set(indices)
    if scored != [i for i in range(len(ids)) if i not in connectors]:
        raise ValueError("Expected one owner per non-connector token")
    if pieces is not None:
        # Align the actual UTF-8 stream, including a code point split across IDs.
        raw = [pieces.get(i) for i in ids]
        cursor = 0
        for unit in row["target_words"]:
            end = cursor
            size = 0
            expected = unit["text"].encode()
            while end < len(ids) and size < len(expected):
                size += len(raw[end])
                end += 1
            if b"".join(raw[cursor:end]) != expected or unit[
                "scored_token_indices"
            ] != [i for i in range(cursor, end) if i not in connectors]:
                raise ValueError("Target unit and native token boundaries differ")
            cursor = end
        if cursor != len(ids) or any(raw[i].strip() for i in connectors):
            raise ValueError("Uncovered tokens or non-whitespace connector")


def run(args):
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    from trajectories import generation

    pieces = generation.Pieces(tok)
    if args.mode != "score":
        segmenter = generation.Segmenter()

    if args.mode == "select":
        from trajectories.selection import load_metricx

        metricx = load_metricx(args.metricx, args.metricx_tokenizer)
        student = AutoTokenizer.from_pretrained(
            str(args.student), local_files_only=True
        )
        return convert(
            args.source,
            args.destination,
            lambda row: choose(row, metricx, tok, pieces, segmenter, student),
        )

    from vllm import LLM, SamplingParams

    eos = json.loads((args.model / "config.json").read_text(encoding="utf-8"))[
        "eos_token_id"
    ]
    stops = set(eos if isinstance(eos, list) else [eos])
    engine = LLM(
        model=str(args.model), seed=42, **scoring.OPTIONS, logprobs_mode="raw_logprobs"
    )
    try:
        params = SamplingParams(
            temperature=0.7,
            top_k=-1,
            top_p=1.0,
            repetition_penalty=1.0,
            max_tokens=1,
            prompt_logprobs=0,
            flat_logprobs=True,
            detokenize=False,
        )

        def infer(row):
            d = direction(row)
            if args.mode == "generate":
                result = generation.translate(
                    engine, tok, segmenter, pieces, row, d, stops
                )
                # The sampled reference must itself be scoreable before replacement.
                ends = [0] + [w["char_end"] for w in result["source_words"]]
                for _ in scoring.score_batches(
                    tok, d, result["text"], ends, result["target_ids"]
                ):
                    pass
                result["alternatives"] = generation.greedy_candidates(
                    result, d, engine, tok, SamplingParams, stops
                )
                return result
            validate_structure(row)
            check_ids(row, tok, stops, pieces)
            row.pop("alternatives", None)
            result, matrix = scoring.score(engine, tok, row, d, params)
            result["prefix_scores"] = matrix.tolist()
            return result

        def process(row):
            try:
                return infer(row)
            except scoring.Reject as exc:
                if args.strict:
                    raise
                print(
                    json.dumps(dict(sample_id=row["sample_id"], rejected=str(exc))),
                    file=sys.stderr,
                )
                return None

        return convert(args.source, args.destination, process)
    finally:
        engine.llm_engine.engine_core.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("generate", "select", "score"):
        sub = modes.add_parser(mode)
        sub.add_argument("source", type=Path)
        sub.add_argument("destination", type=Path)
        sub.add_argument(
            "--model", type=Path, required=True, help="Local Hy-MT2-30B-A3B checkpoint"
        )
        if mode != "select":
            policy = sub.add_mutually_exclusive_group()
            policy.add_argument(
                "--skip-rejected",
                dest="strict",
                action="store_false",
                help="Log expected teacher rejections to stderr and continue (default)",
            )
            policy.add_argument(
                "--strict",
                action="store_true",
                help="Abort on the first teacher rejection",
            )
            sub.set_defaults(strict=False)
        if mode == "select":
            sub.add_argument("--metricx", type=Path, required=True)
            sub.add_argument("--metricx-tokenizer", type=Path, required=True)
            sub.add_argument(
                "--student", type=Path, required=True, help="Local Qwen3-ASR tokenizer"
            )
    args = parser.parse_args()
    print(f"Wrote {run(args)} clips to {args.destination}")


if __name__ == "__main__":
    main()
