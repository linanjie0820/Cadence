"""Use one 400 ms reference schedule for all supported ChatML turn sizes."""

import random

BASE_MS = 400
SCALES = tuple(range(BASE_MS, 8001, BASE_MS))


def block_causal(cfg):
    mode = cfg["streaming"].get("encoder_mode", "rolling")
    if mode not in ("rolling", "block_causal", "block_causal_400"):
        raise ValueError(f"Unknown streaming encoder mode: {mode}")
    return mode != "rolling"


def acoustic_block_ms(stream, submit_ms):
    setting = stream.get("encoder_block_ms", BASE_MS)
    block = submit_ms if setting == "follow_submit" else setting
    if type(block) is not int or not 0 < block <= submit_ms or submit_ms % block or block % 80:
        raise ValueError(
            "encoder_block_ms must be a positive multiple of 80 ms dividing the submission interval"
        )
    if stream.get("encoder_mode") == "block_causal_400" and block != BASE_MS:
        raise ValueError("Use encoder_mode: block_causal to configure a different block size")
    return block


def base_preparation(cfg):
    if not block_causal(cfg):
        return cfg
    options = dict(cfg["streaming"], submit_ms=BASE_MS)
    options.pop("encoder_mode")
    options.pop("encoder_block_ms", None)
    options.pop("train_submit_ms", None)
    if options.get("protocol") == "stream_pulse_v1":
        options["protocol"] = "chatml_stream_v1"
    options.pop("train_cadence_start_steps", None)
    return {**cfg, "streaming": options}


def group_writes(writes, ms):
    if ms not in SCALES:
        raise ValueError(f"Unsupported ChatML interval: {ms}")
    multiple = ms // BASE_MS
    result = []
    for k, text in writes:
        turn = (k + multiple - 1) // multiple
        if result and turn == result[-1][0]:
            result[-1][1] += text
        else:
            result.append([turn, text])
    return result


def cadence_for_step(scales, seed, step, start_steps=None):
    """All ranks and accumulation microbatches share this optimizer update's interval."""
    if start_steps is not None:
        # Trainer.global_step counts completed updates. YAML numbers the next update from one.
        from bisect import bisect_right

        return scales[bisect_right(start_steps, step + 1) - 1]
    cycle, offset = divmod(step, len(scales))
    generator = random.Random(f"{seed}/{cycle}")
    return generator.sample(list(scales), len(scales))[offset]
