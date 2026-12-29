"""Limit single-turn loops before any irreversible public commit."""


def stop(body):
    n = len(body)
    if n >= 127:
        return "cap"
    for p in range(1, min(8, n // 5) + 1):
        size = max(10, 5 * p)
        if body[-size:-p] == body[-size + p :]:
            return "loop" + str(p)
    return ""


def trim(body, previous=()):
    if body and len(previous) >= 2 and previous[-1] == previous[-2] == body:
        return []

    hit = stop(body)
    if hit.startswith("loop"):
        p = int(hit[4:])
        return body[: len(body) - max(10, 5 * p)]
    return body
