"""Causal 8 s windows, anchored to Qwen's original 100-mel-frame convolution grid."""

from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from .prepare import HISTORY, HOP, RATE, vectors


def updates(n, hop=HOP):
    if n <= 0:
        raise ValueError("Empty recording")
    return [*range(hop, n, hop), n]


def _pad_mel_window(window, start):
    # Prefix zeros preserve CNN phase without reading sound before the window.
    phase = start % RATE
    padded = np.pad(window, (phase, (-(phase + len(window))) % 160))
    return padded, phase


def make_mel(extractor, window, start):
    padded, phase = _pad_mel_window(window, start)
    with torch.autocast("cpu", enabled=False):
        features = extractor(
            [padded],
            sampling_rate=RATE,
            padding=True,
            truncation=False,
            return_attention_mask=True,
            return_tensors="pt",
        )
    frames = len(padded) // 160
    return features.input_features[0, :, :frames], vectors(phase)


class RollingLogMel:
    """Cache only raw log-mel frames whose full STFT support is in both windows."""

    def __init__(self, extractor):
        if (extractor.sampling_rate, extractor.n_fft, extractor.hop_length, extractor.dither) != (
            RATE,
            400,
            160,
            0.0,
        ):
            raise ValueError("Rolling log-mel requires the undithered 16 kHz Qwen frontend")
        self.hop = extractor.hop_length
        self.fft = extractor.n_fft
        self.hann = torch.hann_window(self.fft, dtype=torch.float32)
        self.filters = torch.from_numpy(extractor.mel_filters).float().T
        self.previous = None

    def _frames(self, reflected, first, stop):
        audio = reflected[:, first * self.hop : (stop - 1) * self.hop + self.fft]
        stft = torch.stft(
            audio, self.fft, self.hop, window=self.hann, center=False, return_complex=True
        )
        return (self.filters @ stft.abs().square()).clamp_min_(1e-10).log10_()[0]

    @torch.autocast("cpu", enabled=False)
    def make_mel(self, window, start):
        padded, phase = _pad_mel_window(window, start)
        signal = torch.from_numpy(padded).to(torch.float32).view(1, -1)
        half = self.fft // 2
        if signal.shape[-1] <= half:
            # A short isolated tail can have just one 10 ms frame. Continue the
            # same reflection convention through both ends for the 400-point FFT.
            reflected = torch.from_numpy(np.pad(padded, (half, half), mode="reflect")).view(1, -1)
        else:
            reflected = F.pad(signal, (half, half), mode="reflect")
        count = len(padded) // self.hop
        origin = (start - phase) // self.hop
        # Absolute, half-open range of frames independent of the window's padding.
        first = (start + half + self.hop - 1) // self.hop
        stop = (start + len(window) - half) // self.hop + 1
        left, right = first, first
        if self.previous is not None:
            old, old_origin, old_first, old_stop = self.previous
            left, right = max(first, old_first), min(stop, old_stop)
        if right <= left:
            raw = self._frames(reflected, 0, count)
        else:
            parts = []
            if left > origin:
                parts.append(self._frames(reflected, 0, left - origin))
            parts.append(old[:, left - old_origin : right - old_origin])
            if right < origin + count:
                parts.append(self._frames(reflected, right - origin, count))
            raw = torch.cat(parts, dim=1)
        self.previous = raw, origin, first, stop
        # The loudest frame (and therefore the clipping floor) can change on any update.
        mel = (torch.maximum(raw, raw.max() - 8.0) + 4.0) / 4.0
        return mel, vectors(phase)


@torch.no_grad()
def encode_windows(offline, windows, *, spectrum=None):
    """Each (audio, absolute window start, number of NEW vectors) is independent."""
    tower = offline.base.thinker.audio_tower
    extractor = offline.processor.feature_extractor
    device = next(tower.parameters()).device
    inputs = [
        spectrum.make_mel(wave, start) if spectrum is not None else make_mel(extractor, wave, start)
        for wave, start, _ in windows
    ]
    buckets = defaultdict(list)
    chunks = [[] for _ in windows]
    for i, (mel, _) in enumerate(inputs):
        # A short standalone window must have the same right CNN padding as online.
        width = min(mel.size(-1), 100)
        for j, piece in enumerate(mel.T.split(100)):
            buckets[width].append((i, j, piece))
            chunks[i].append(None)
    for width, batch in buckets.items():
        x = torch.stack([F.pad(part, (0, 0, 0, width - len(part))) for _, _, part in batch])
        x = x.transpose(1, 2).unsqueeze(1).to(device=device, dtype=offline.audio_dtype)
        pieces = []
        for sub in x.split(tower.conv_chunksize):
            y = F.gelu(tower.conv2d3(F.gelu(tower.conv2d2(F.gelu(tower.conv2d1(sub))))))
            b, c, f, t = y.shape
            y = tower.conv_out(y.permute(0, 3, 1, 2).contiguous().view(b, t, c * f))
            pieces.append(y + tower.positional_embedding.positional_embedding[:t].to(y))
        for (i, j, part), piece in zip(batch, torch.cat(pieces)):
            chunks[i][j] = piece[: (len(part) + 7) // 8]
    seqs = [torch.cat(parts)[phase:] for parts, (_, phase) in zip(chunks, inputs)]
    sizes = [len(s) for s in seqs]
    for (wave, start, fresh), seq in zip(windows, seqs):
        expected = vectors(start + len(wave)) - vectors(start)
        if len(seq) != expected or not 0 < fresh <= expected <= 104:
            raise ValueError("Wrong rolling audio window/grid length")
    if device.type == "cpu" and len(seqs) > 1:
        raise ValueError("CPU acceptance must process isolated windows individually")
    # Qwen FlashAttention's cumulative lengths isolate every window, including windows
    # from the same recording. No offline attention across future updates.
    cu = torch.tensor([0, *sizes], device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    offline._prepare_audio({})
    x = torch.cat(seqs)
    for layer in tower.layers:
        x = layer(x, cu)[0]
    x = tower.proj2(tower.act(tower.proj1(tower.ln_post(x))))
    return [y[-fresh:].clone() for y, (_, _, fresh) in zip(x.split(sizes), windows)]


def feature_stream(offline, wave, window_batch=1, *, hop=HOP, cache_spectrogram=False):
    """Yield NEW feature blocks only. window_batch=1 is the real-time decode path."""
    previous = 0
    pending = []
    spectrum = RollingLogMel(offline.processor.feature_extractor) if cache_spectrogram else None

    def flush():
        windows = [w for w in pending if w[2]]
        result = iter(encode_windows(offline, windows, spectrum=spectrum)) if windows else iter(())
        for _, _, fresh in pending:
            if fresh:
                yield next(result)
            else:
                weight = offline.base.thinker.model.embed_tokens.weight
                yield weight.new_empty((0, weight.shape[-1]), dtype=offline.audio_dtype)

    for end in updates(len(wave), hop):
        start = max(0, end - HISTORY)
        fresh = vectors(end) - vectors(previous)
        pending.append((wave[start:end], start, fresh))
        previous = end
        if len(pending) == window_batch:
            yield from flush()
            pending.clear()
    if pending:
        yield from flush()


class RollingAudio:
    """Per-recording waveform for online submission on the same grid as training."""

    def __init__(self, offline, *, hop=HOP):
        self.offline = offline
        self.hop = hop
        self.wave = np.empty(0, dtype=np.float32)
        self.end = 0

    def push(self, wave):
        if wave.ndim != 1 or not 0 < len(wave) <= self.hop or self.end % self.hop:
            raise ValueError("Expected one complete submission interval, or a final partial update")
        prev = self.end
        self.end += len(wave)
        self.wave = np.concatenate((self.wave, wave))[-HISTORY:]
        fresh = vectors(self.end) - vectors(prev)
        if fresh:
            return encode_windows(self.offline, [(self.wave, self.end - len(self.wave), fresh)])[0]
        weight = self.offline.base.thinker.model.embed_tokens.weight
        return weight.new_empty((0, weight.shape[-1]), dtype=self.offline.audio_dtype)
