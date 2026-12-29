"""Sentence translation and word boundaries from the Cadence data preparation pipeline."""

import ctypes
import ctypes.util
import hashlib
import math
import re
import unicodedata

from trajectories.scoring import GENERATE, OPTIONS, Reject, rendered

WENET_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
EN_WORD = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*")
EN_SOURCE_WORD = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
LINK = re.compile(
    r"(?:[a-z][a-z0-9+.-]*://|www\.)[^\s<>]+"
    r"|[a-z0-9.!#$%&'*+/=?^_\x60{|}~-]+@[a-z0-9-]+(?:\.[a-z0-9-]+)+"
    r"|(?<![a-z0-9-])(?:[a-z0-9-]+\.)+[a-z]{2,63}(?::\d+)?(?:[/?#][^\s<>]*)?",
    re.I | re.ASCII,
)


class FilteredTranslation(Reject):
    def __init__(self, row, reasons):
        super().__init__(reasons[0])
        self.row = dict(
            row, translation_filter={"primary": reasons[0], "matched": reasons}
        )


def periodic_translation(text):
    import regex

    compact = regex.sub(r"[\p{P}\s]+", "", text)
    for width in range(1, min(8, len(compact) // 8) + 1):
        count, rest = divmod(len(compact), width)
        if not rest and compact == compact[:width] * count:
            return True
    return False


def source_repeats_english(text):
    words = EN_SOURCE_WORD.findall(text.casefold())
    for width in range(1, len(words) // 8 + 1):
        for start in range(len(words) - width * 8 + 1):
            if words[start : start + 8 * width] == words[start : start + width] * 8:
                return True
    return False


def translation_filter(direction, source, text, ids, tok, vocab):
    import regex

    reasons = []
    if not isinstance(text, str) or not regex.search(r"[\p{L}\p{N}]", text):
        reasons.append("empty_translation")
    valid = (
        isinstance(ids, list)
        and bool(ids)
        and all(type(i) is int and i in vocab for i in ids)
    )
    if (
        not valid
        or tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        != text
    ):
        reasons.append("invalid_token_ids")
    if isinstance(text, str):
        if direction == "en2zh":
            if (
                not regex.search(r"\p{Script=Han}", text)
                and len(EN_WORD.findall(LINK.sub(" ", text))) >= 10
            ):
                reasons.append("untranslated_english")
            if periodic_translation(text) and not source_repeats_english(source):
                reasons.append("generation_loop")
        else:
            han, latin = len(WENET_HAN.findall(text)), len(re.findall("[A-Za-z]", text))
            if han and (
                text.strip() == source.strip()
                or (han >= 4 and latin < han / 2)
                or not latin
            ):
                reasons.append("source_copied_or_target_chinese")
            if periodic_translation(text) and not periodic_translation(source):
                reasons.append("generation_loop")
            # Wenet's existing filter returns the first reason.
            reasons = reasons[:1]
    return reasons


class Segmenter:
    """PySBD sentence spans and ICU lexical words, preserving the original text."""

    def __init__(self):

        import pysbd

        self.splitters = {
            lang: pysbd.Segmenter(language=lang, clean=False, char_span=True)
            for lang in ("en", "zh")
        }
        library = ctypes.util.find_library("icuuc")
        if not library:
            raise RuntimeError(
                "Missing libicuuc for reproducible word and sentence boundaries"
            )
        lib = ctypes.CDLL(library)
        match = re.search(r"\.so\.(\d+)", library)
        suffix = "_" + match[1] if match else ""
        i32, ptr, u16 = ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint16
        self.abi = library
        for name, args, result in [
            (
                "ubrk_open",
                [i32, ctypes.c_char_p, ctypes.POINTER(u16), i32, ctypes.POINTER(i32)],
                ptr,
            ),
            ("ubrk_close", [ptr], None),
            ("ubrk_first", [ptr], i32),
            ("ubrk_next", [ptr], i32),
            ("ubrk_getRuleStatus", [ptr], i32),
        ]:
            func = getattr(lib, name + suffix)
            func.argtypes, func.restype = args, result
            setattr(self, name, func)

    def breaks(self, text, lang, kind):
        if not text:
            return []
        raw = text.encode("utf-16-le")
        boundaries = {0: 0}
        units = 0
        for i, char in enumerate(text, 1):
            units += 1 + (ord(char) > 0xFFFF)
            boundaries[units] = i
        buf = (ctypes.c_uint16 * units).from_buffer_copy(raw)
        err = ctypes.c_int32()
        locale = "en@ss=standard" if lang == "en" and kind == 3 else lang
        handle = self.ubrk_open(kind, locale.encode(), buf, units, ctypes.byref(err))
        if err.value > 0 or not handle:
            raise RuntimeError(f"ICU break iterator failed: {err.value}")
        spans = []
        try:
            a = self.ubrk_first(handle)
            while (b := self.ubrk_next(handle)) != -1:
                spans.append(
                    (boundaries[a], boundaries[b], self.ubrk_getRuleStatus(handle))
                )
                a = b
        finally:
            self.ubrk_close(handle)
        return spans

    def pysbd_spans(self, text, lang):
        spans, cursor = [], 0
        for part in self.splitters[lang].segment(text):
            start, end = part.start, part.end
            if (
                not cursor <= start < end <= len(text)
                or text[cursor:start].strip()
                or text[start:end] != part.sent
            ):
                raise Reject("pysbd_sentence_offsets_do_not_cover_source")
            if part.sent.strip():
                spans.append((start, end))
            cursor = end
        if text[cursor:].strip() or not spans:
            raise Reject("pysbd_uncovered_source")
        return spans

    def sentence_plan(self, text, lang):
        reason = None
        try:
            spans = self.pysbd_spans(text, lang)
        except Reject as exc:
            # Repeated ellipses may give overlapping PySBD char offsets. Keep
            # an auditable fallback boundary plan on the exact original text.
            reason = str(exc)
            spans = [(a, b) for a, b, _ in self.breaks(text, lang, 3)]
        sentences, leading = [], None
        for a, b in spans:
            if any(c.isalnum() for c in text[a:b]):
                sentences.append((a if leading is None else leading, b))
                leading = None
            elif sentences:
                sentences[-1] = (sentences[-1][0], b)
            elif leading is None:
                leading = a
        if not sentences:
            raise Reject("no_lexical_source_sentence")
        previous = 0
        for a, b in sentences:
            if not previous <= a < b <= len(text) or text[previous:a].strip():
                raise RuntimeError("Incomplete final sentence plan")
            previous = b
        if text[previous:].strip():
            raise RuntimeError("Uncovered final sentence suffix")
        return sentences, reason

    def sentences(self, text, lang):
        return self.sentence_plan(text, lang)[0]

    def words(self, text, lang):
        lex = []
        for a, b, status in self.breaks(text, lang, 1):
            if status < 100:
                continue
            if (
                lang == "en"
                and lex
                and text[lex[-1][1] : a] in ("-", "‐", "‑", "'", "’")
                and text[lex[-1][1] - 1].isalnum()
                and text[a].isalnum()
            ):
                lex[-1] = (lex[-1][0], b)
            else:
                lex.append((a, b))
        if not lex:
            raise Reject("no_lexical_words")
        cuts = [0]
        for (_, end), (start, _) in zip(lex, lex[1:]):
            # Attach trailing punctuation to the previous word. Whitespace and
            # an opening delimiter leading into a new word travel with that word.
            gap = text[end:start]
            pos = len(gap)
            for j, char in enumerate(gap):
                if (
                    unicodedata.category(char) in ("Ps", "Pi")
                    or char in ('"', "'")
                    and j
                    and gap[j - 1].isspace()
                ):
                    pos = j
                    break
            while pos and gap[pos - 1].isspace():
                pos -= 1
            cuts.append(end + pos)
        cuts.append(len(text))
        return [
            {
                "text": text[a:b],
                "char_start": a,
                "char_end": b,
                "lexical_text": text[l:r],
            }
            for (a, b), (l, r) in zip(zip(cuts, cuts[1:]), lex)
        ]


def source_words(row, segmenter, lang):
    text, stamps = row["text"], row["timestamps"]
    if not text or not stamps:
        raise Reject("empty_source")
    if (
        row.get("timestamp_reference", "segment_start") != "segment_start"
        or row.get("timestamp_unit", "seconds") != "seconds"
    ):
        raise Reject("invalid_timestamp_coordinate")
    mapping, cursor, last_end = {}, 0, 0.0
    for idx, stamp in enumerate(stamps):
        start, end = stamp["start"], stamp["end"]
        if (
            not math.isfinite(start)
            or not math.isfinite(end)
            or not 0 <= start <= end
            or end < last_end
            or end > row["duration"] + 1e-6
        ):
            raise Reject("timestamp_out_of_range")
        last_end = end
        for char in stamp["text"]:
            if char.isspace():
                continue
            while cursor < len(text) and text[cursor].isspace():
                cursor += 1
            if cursor >= len(text) or text[cursor] != char:
                raise Reject("timestamp_text_differs_from_transcript")
            mapping[cursor] = idx
            cursor += 1
    if text[cursor:].strip():
        raise Reject("uncovered_source_suffix")
    words = segmenter.words(text, lang)
    for word in words:
        covered = [
            mapping[k]
            for k in range(word["char_start"], word["char_end"])
            if k in mapping
        ]
        word.update(
            stamp_start=covered[0],
            stamp_end=covered[-1] + 1,
            start=stamps[covered[0]]["start"],
            end=stamps[covered[-1]]["end"],
        )
    return words


class Pieces:
    """Map the original HY IDs to exact UTF-8 byte boundaries, including split characters."""

    def __init__(self, tok):
        self.tok, self.cache = tok, {}
        self.vocab = set(tok.get_vocab().values())
        visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
        self.alphabet = {chr(i): i for i in visible}
        self.alphabet.update(
            {
                chr(256 + j): i
                for j, i in enumerate(i for i in range(256) if i not in visible)
            }
        )

    def get(self, i):
        if i not in self.cache:
            s = self.tok.decode(
                [i], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            if "\ufffd" in s:
                piece = self.tok.convert_ids_to_tokens(i)
                try:
                    raw = bytes(self.alphabet[c] for c in piece)
                except KeyError:
                    raise Reject("non_bytelevel_token")
            else:
                raw = s.encode()
            if not raw:
                raise Reject("empty_target_token")
            self.cache[i] = raw
        return self.cache[i]


def target_words(tok, pieces, segmenter, lang, text, ids, connector_indices):
    words = segmenter.words(text, lang)
    boundaries = {0: 0}
    buf = bytearray()
    for i, token_id in enumerate(ids, 1):
        buf.extend(pieces.get(token_id))
        boundaries[len(buf)] = i
    if (
        buf != text.encode()
        or tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        != text
    ):
        raise Reject("target_ids_do_not_reconstruct")
    # Keep every lexical boundary that is also a native token boundary;
    # a token spanning two words cannot yield two exact conditional scores.
    merged, lexical, byte_cursor, word_start, token_start = [], [], 0, 0, 0
    for w in words:
        byte_cursor += len(w["text"].encode())
        lexical.append(w["lexical_text"])
        if byte_cursor not in boundaries:
            continue
        token_end = boundaries[byte_cursor]
        scored = [
            i for i in range(token_start, token_end) if i not in connector_indices
        ]
        if not scored:
            raise Reject("word_has_no_generated_tokens")
        merged.append(
            dict(
                text=text[word_start : w["char_end"]],
                lexical_words=lexical,
                char_start=word_start,
                char_end=w["char_end"],
                token_start=token_start,
                token_end=token_end,
                scored_token_indices=scored,
            )
        )
        lexical, word_start, token_start = [], w["char_end"], token_end
    if token_start != len(ids) or "".join(w["text"] for w in merged) != text:
        raise Reject("uncovered_target_suffix")
    return merged


def stable_seed(sample_id, sentence_index):
    raw = f"42/{sample_id}/{sentence_index}".encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], "big") & 0x7FFFFFFF


def translate(engine, tok, seg, pieces, row, direction, eos):
    from vllm import SamplingParams

    src, tgt = direction.split("2")
    words = source_words(row, seg, src)
    spans, fallback = seg.sentence_plan(row["text"], src)
    if not spans:
        raise Reject("empty_sentence_list")
    requests, params = [], []
    for j, (a, b) in enumerate(spans):
        prompt = rendered(tok, direction, row["text"][a:b].strip())
        if len(prompt) + GENERATE["max_tokens"] > OPTIONS["max_model_len"]:
            raise Reject(f"sentence_prompt_exceeds_context:{j + 1}")
        requests.append({"prompt_token_ids": prompt})
        params.append(
            SamplingParams(
                **GENERATE,
                seed=stable_seed(row["sample_id"], j),
                stop_token_ids=sorted(eos),
                detokenize=False,
            )
        )
    results = engine.generate(requests, params, use_tqdm=False)
    text, ids, connector, sentences = "", [], [], []
    for j, ((a, b), req, response) in enumerate(
        zip(spans, requests, results, strict=True)
    ):
        if (
            list(response.prompt_token_ids) != req["prompt_token_ids"]
            or len(response.outputs) != 1
        ):
            raise RuntimeError("Unexpected translation response")
        out = response.outputs[0]
        native = list(out.token_ids)
        if out.finish_reason == "length":
            raise Reject(f"no_eos_at_token_limit:{j + 1}:{len(native)}")
        if (
            out.finish_reason != "stop"
            or not native
            or native[-1] not in eos
            or any(i in eos for i in native[:-1])
        ):
            raise RuntimeError(f"Unexpected vLLM stop reason: {out.finish_reason}")
        eos_id = native.pop()
        delta = tok.decode(
            native, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        if not delta.strip():
            raise Reject(f"empty_sentence_translation:{j + 1}")
        join = (
            " "
            if tgt == "en"
            and text
            and not text[-1].isspace()
            and not delta[0].isspace()
            else ""
        )
        join_ids = tok.encode(join, add_special_tokens=False) if join else []
        connector.extend(range(len(ids), len(ids) + len(join_ids)))
        ids.extend(join_ids)
        text += join
        start = len(ids)
        ids.extend(native)
        text += delta
        sentences.append(
            dict(
                source_start_char=a,
                source_end_char=b,
                source_text=row["text"][a:b].strip(),
                translation=delta,
                token_start=start,
                token_end=len(ids),
                separator=join,
                eos_token_id=eos_id,
                seed=stable_seed(row["sample_id"], j),
            )
        )
    result = dict(
        row,
        translation=text,
        target_ids=ids,
        connector_token_indices=connector,
        sentence_segmentation="icu_fallback" if fallback else "pysbd_0.3.4",
        sentence_segmentation_fallback_reason=fallback,
        source_words=words,
        sentences=sentences,
    )
    reasons = translation_filter(direction, row["text"], text, ids, tok, pieces.vocab)
    if reasons:
        raise FilteredTranslation(result, reasons)
    result["target_words"] = target_words(
        tok, pieces, seg, tgt, text, ids, set(connector)
    )
    return result


def greedy_candidates(row, direction, engine, tok, sampling_params, eos):
    """Return at most one distinct, well-formed alternative per sentence."""
    prompts, params, indices = [], [], []
    for j, sentence in enumerate(row["sentences"]):
        ids = rendered(tok, direction, sentence["source_text"].strip())
        if len(ids) + 384 > OPTIONS["max_model_len"]:
            continue
        prompts.append(dict(prompt_token_ids=ids))
        params.append(
            sampling_params(
                temperature=0.0,
                max_tokens=384,
                seed=stable_seed(row["sample_id"], j),
                stop_token_ids=sorted(eos),
                detokenize=False,
            )
        )
        indices.append(j)
    items = []
    for a in range(0, len(indices), 64):
        out = engine.generate(prompts[a : a + 64], params[a : a + 64], use_tqdm=False)
        for j, reply in zip(indices[a : a + 64], out, strict=True):
            ref = row["sentences"][j]["translation"].strip()
            x = reply.outputs[0]
            ids = list(x.token_ids)
            if x.finish_reason != "stop" or len(ids) < 2 or ids[-1] not in eos:
                continue
            end = ids.pop()
            if eos.intersection(ids):
                continue
            text = tok.decode(
                ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            t = text.strip()
            if not t or t == ref or len(t) > 3 * len(ref) + 20:
                continue
            if re.search(
                r"<\||\ufffd|[\r\n]|^(?:原文|已有译文|译文|翻译|translation)[:：]",
                text,
                re.I,
            ):
                continue
            items.append(dict(j=j, text=text, ids=ids, eos=end))
    return items


def rebuild(r, d, edits, tok, pieces, seg):
    text = ""
    ids = []
    conn = []
    sents = []
    for j, s in enumerate(r["sentences"]):
        e = edits.get(str(j))
        if e is not None:
            assert e["j"] == j
            part, y = e["text"], e["ids"]
            assert (
                part.strip()
                and tok.decode(
                    y, skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
                == part
            )
            s = dict(s, eos_token_id=e["eos"], seed=stable_seed(str(r["sample_id"]), j))
        else:
            part = s["translation"]
            y = r["target_ids"][s["token_start"] : s["token_end"]]
        sep = (
            " "
            if d == "zh2en"
            and text
            and not text[-1].isspace()
            and not part[0].isspace()
            else ""
        )
        spacer = tok.encode(sep, add_special_tokens=False) if sep else []
        conn.extend(range(len(ids), len(ids) + len(spacer)))
        text += sep + part
        ids.extend(spacer)
        k = len(ids)
        ids.extend(y)
        sents.append(
            dict(s, translation=part, token_start=k, token_end=len(ids), separator=sep)
        )
    assert set(edits) <= {str(i) for i in range(len(sents))}
    reasons = translation_filter(d, r["text"], text, ids, tok, pieces.vocab)
    if reasons:
        raise Reject(",".join(reasons))
    units = target_words(tok, pieces, seg, d.split("2")[1], text, ids, set(conn))
    return dict(
        r,
        translation=text,
        target_ids=ids,
        connector_token_indices=conn,
        sentences=sents,
        target_words=units,
    )
