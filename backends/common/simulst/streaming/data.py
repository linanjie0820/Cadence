import math
import numpy as np
import torch


def audio_vector_count(feature_frames):
    """Official Qwen3-ASR chunked convolution length, not floor(T / 8)."""
    frames = int(feature_frames)
    if frames <= 0:
        raise ValueError("Audio has no valid feature frames")
    full, tail = divmod(frames, 100)
    return full * 13 + (tail + 7) // 8


def extract_chunk_features(processor, wave, sample_rate=16000):
    """Extract one independent chunk, never a mel slice from a full recording.

    Very short real tails receive explicit STFT padding. Its synthetic samples
    do not extend the source clock and are excluded from feature attention.
    """
    wave = np.asarray(wave, dtype=np.float32)
    if sample_rate != 16000 or wave.ndim != 1 or not len(wave) or not np.isfinite(wave).all():
        raise ValueError("Expected nonempty finite mono 16 kHz chunk")
    extractor = processor.feature_extractor
    hop = int(getattr(extractor, "hop_length", 160))
    n_fft = int(getattr(extractor, "n_fft", 400))
    true_frames = math.ceil(len(wave) / hop)
    # Round to a hop boundary so the final partial frame is represented. At
    # least n_fft samples avoid reflect-padding failure on a tiny final tail.
    padded_samples = max(n_fft, true_frames * hop)
    padded = np.pad(wave, (0, padded_samples - len(wave)))
    encoded = extractor(
        padded,
        sampling_rate=sample_rate,
        padding=True,
        truncation=False,
        return_attention_mask=True,
        return_tensors="pt",
    )
    features = torch.as_tensor(encoded["input_features"])
    if features.ndim != 3 or features.shape[0] != 1 or features.shape[-1] < true_frames:
        raise ValueError("Feature extractor returned an incompatible chunk shape")
    # Drop only synthetic feature frames; retain all valid frames of this chunk.
    features = features[:, :, :true_frames].contiguous()
    mask = torch.ones((1, true_frames), dtype=torch.long)
    return {
        "input_features": features,
        "feature_attention_mask": mask,
        "audio_vector_count": audio_vector_count(true_frames),
    }
