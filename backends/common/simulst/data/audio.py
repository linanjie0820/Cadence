from functools import lru_cache
import numpy as np
import soundfile as sf


@lru_cache(maxsize=16384)
def audio_info(path):
    info = sf.info(path)
    return {"sample_rate": info.samplerate, "channels": info.channels, "frames": info.frames}


def validate_audio(record):
    info = audio_info(record["audio_path"])
    if info["sample_rate"] != record["sample_rate"] or info["channels"] != 1:
        raise ValueError(f"Audio header disagrees with labels: {record['audio_path']}")
    if (
        record["start_sample"] < 0
        or record["num_samples"] <= 0
        or record["start_sample"] + record["num_samples"] > info["frames"]
    ):
        raise ValueError(f"Audio interval outside file: {record['sample_id']}")
    return info


def read_audio(record):
    validate_audio(record)
    with sf.SoundFile(record["audio_path"]) as f:
        f.seek(record["start_sample"])
        wave = f.read(record["num_samples"], dtype="float32", always_2d=False)
    if wave.ndim != 1 or len(wave) != record["num_samples"] or not np.isfinite(wave).all():
        raise ValueError(f"Invalid decoded audio: {record['sample_id']}")
    return wave
