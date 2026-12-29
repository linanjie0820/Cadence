"""Restore transcript punctuation to aligned tokens without changing any times.

The aligner removes punctuation when preparing lexical tokens. Recover original
spelling and punctuation from the ASR transcript using exact lexical matching.
Trailing punctuation belongs to the preceding token; opening quotes/brackets
belong to the following token. Internal URL dots and hyphens are preserved.
Original aligner token text is retained in raw_text. No new timing is invented.
"""

import unicodedata


def lexical_positions(text):
    chars, positions = [], []
    for index, char in enumerate(text):
        for normalized in unicodedata.normalize("NFKC", char).casefold():
            if normalized.isalnum():
                chars.append(normalized)
                positions.append(index)
    return "".join(chars), positions


def restore_timestamp_punctuation(transcript, timestamps):
    if not timestamps:
        if lexical_positions(transcript)[0]:
            raise ValueError("Nonempty transcript has no aligned tokens")
        return []
    full_key, positions = lexical_positions(transcript)
    token_keys = [
        lexical_positions(token.get("raw_text", token["text"]))[0]
        for token in timestamps
    ]
    if any(not key for key in token_keys):
        raise ValueError("Aligned token has no letters or numbers")
    if "".join(token_keys) != full_key:
        raise ValueError(
            "Transcript and aligned tokens differ; refusing to guess punctuation"
        )
    spans = []
    cursor = 0
    for key in token_keys:
        spans.append([positions[cursor], positions[cursor + len(key) - 1] + 1])
        cursor += len(key)
    starts = [span[0] for span in spans]
    ends = [span[1] for span in spans]
    starts[0] = 0
    ends[-1] = len(transcript)
    for i in range(len(spans) - 1):
        left_end, right_start = spans[i][1], spans[i + 1][0]
        gap = transcript[left_end:right_start]
        # Symbols following the last space (e.g. $5) prefix the next token.
        whitespace_ends = [j + 1 for j, char in enumerate(gap) if char.isspace()]
        split = whitespace_ends[-1] if whitespace_ends else len(gap)
        for j, char in enumerate(gap):
            is_open = unicodedata.category(char) in ("Ps", "Pi")
            is_ascii_open = char in ('"', "'") and j > 0 and gap[j - 1].isspace()
            if is_open or is_ascii_open:
                split = j
                break
        boundary = left_end + split
        ends[i] = boundary
        starts[i + 1] = boundary
    restored = []
    for token, start, end, key in zip(timestamps, starts, ends, token_keys):
        original = transcript[start:end].strip()
        if lexical_positions(original)[0] != key:
            raise ValueError("Character mapping crosses a lexical token boundary")
        restored.append(
            {
                **token,
                "text": original,
                "raw_text": token.get("raw_text", token["text"]),
            }
        )
    nonspace = lambda value: "".join(char for char in value if not char.isspace())
    if nonspace("".join(token["text"] for token in restored)) != nonspace(transcript):
        raise ValueError("Punctuation reconstruction did not preserve the transcript")
    return restored
