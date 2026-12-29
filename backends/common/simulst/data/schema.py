import unicodedata
from pathlib import Path


def get_field(row, path):
    for key in path.split("."):
        row = row[key]
    return row


def clean_text(value):
    if not isinstance(value, str):
        raise ValueError("Text must be a string")
    return unicodedata.normalize("NFC", value).strip()


LANGUAGE_NAMES = {"en": "English", "zh": "Chinese"}


def translation_instruction(task, source, target):
    return task["prompt_template"].format(
        source_language_name=LANGUAGE_NAMES[source],
        target_language_name=LANGUAGE_NAMES[target],
    )


def filtered_translation(raw, cfg, source, line_number, direction):
    src, tgt = {"en2zh": ("en", "zh"), "zh2en": ("zh", "en")}[direction]
    if raw["language"] != LANGUAGE_NAMES[src]:
        raise ValueError(f"Source language disagrees with {direction}")
    rate = cfg["data"]["audio"]["sample_rate"]
    # Both endpoints are relative to the original recording.
    begin = round(raw["source_start"] * rate)
    end = round(raw["source_end"] * rate)
    row = {
        "sample_id": raw["audio_id"],
        "audio_path": raw["audio_path"],
        "start_sample": begin,
        "num_samples": end - begin,
        "sample_rate": rate,
        "source_language": src,
        "target_language": tgt,
        "source_text": raw["text"],
        "target_text": raw["translation"],
    }
    return validate_record(row, cfg, source, line_number)


def canonical_record(raw, cfg, source, line_number):
    fields = cfg["data"]["field_map"]
    out = {key: get_field(raw, path) for key, path in fields.items()}
    for key in ("source_language", "target_language"):
        out[key] = raw.get(key, cfg["task"][key])
        if out[key] != cfg["task"][key]:
            raise ValueError(f"Unexpected {key}: {out[key]}")
    return validate_record(out, cfg, source, line_number)


def validate_record(out, cfg, source, line_number):
    for key in ("start_sample", "num_samples", "sample_rate"):
        if isinstance(out[key], bool) or not isinstance(out[key], int):
            raise ValueError(f"{key} must be an integer")
    if out["start_sample"] < 0 or out["num_samples"] <= 0:
        raise ValueError("Invalid sample interval")
    if out["sample_rate"] != cfg["data"]["audio"]["sample_rate"]:
        raise ValueError("Unexpected labeled sample rate")
    if out["num_samples"] / out["sample_rate"] > cfg["data"]["audio"]["max_seconds"] + 1e-6:
        raise ValueError("Audio exceeds configured maximum")
    out["sample_id"] = str(out["sample_id"])
    if not out["sample_id"]:
        raise ValueError("Empty sample ID")
    path = Path(out["audio_path"]).expanduser()
    out["audio_path"] = str(
        (path if path.is_absolute() else Path(cfg["_workspace"]) / path).resolve()
    )
    for key in ("source_text", "target_text"):
        out[key] = clean_text(out[key])
        if not out[key]:
            raise ValueError(f"Empty {key}")
        if "<|im_" in out[key] or "<|audio_" in out[key]:
            raise ValueError("Special tokens in reference text")
    out["provenance"] = {"source_jsonl": str(source), "line_number": line_number}
    if cfg["data"].get("source_schema") == "filtered_translation":
        return out
    refs = out["sentence_refs"]
    if not isinstance(refs, list) or not refs:
        raise ValueError("Missing sentence references for the fixed scoring protocol")
    for ref in refs:
        for key in ("source_text", "reference_text"):
            if not clean_text(ref.get(key, "")):
                raise ValueError("Empty sentence reference")
    normalize = lambda s: "".join(unicodedata.normalize("NFC", s).split())
    if normalize("".join(x["reference_text"] for x in refs)) != normalize(out["target_text"]):
        raise ValueError("Sentence reference translation does not reconstruct complete target")
    if normalize(" ".join(x["source_text"] for x in refs)) != normalize(out["source_text"]):
        raise ValueError("Sentence reference transcript does not reconstruct complete source")
    return out
