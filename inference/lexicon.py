"""Apply the finite English lexical guard using the model tokenizer."""

import collections, unicodedata, re

V = 151644
HAN = re.compile("[\u3400-\u9fff\U00020000-\U0002ebef]")


def han(s):
    return len(HAN.findall(unicodedata.normalize("NFKC", s)))


def marker(s):
    if han(s):
        return 1
    return 2 if "\ufffd" in s else 0


def flags(tokenizer, device):
    import torch

    # The guard is only used for Mandarin-to-English generation.
    table = bytearray(
        marker(tokenizer.decode([i], skip_special_tokens=True, clean_up_tokenization_spaces=False))
        for i in range(V)
    )
    return torch.frombuffer(table, dtype=torch.uint8).to(device)


class Prefer:
    def __init__(self, target, mode, device, tokenizer):
        assert target in ("zh", "en") and mode in ("bounded", "strict", "free")
        self.target = target
        self.mode = mode
        self.strength = 5.922028980155121
        if target != "en":
            return
        self.ids = flags(tokenizer, device)
        self.ban = self.ids.ne(0)
        self.trace = collections.Counter(
            checks=0,
            opportunities=0,
            decisions=0,
            han=0,
            broken=0,
            repeated=0,
            terminal=0,
            opening=0,
        )

    def __call__(self, s, z, first=False, entry=False):
        if self.target != "en" or self.mode == "free":
            return z
        import torch

        self.trace["checks"] += 1
        t = z[:V].float().clone()
        t[[k for k in s.forbidden_generation_token_ids if 0 <= k < V]] = -torch.inf
        v, i = t.max(0)
        # Never convert a STOP or a READ into a word. For a lexical token,
        # keep the competing STOP margin unchanged.
        if not bool(self.ban[i]):
            return z
        if not first and z[s.eot_id] + (s.wait_bias if entry else 0.0) >= v:
            return z
        self.trace["opportunities"] += 1
        kind = int(self.ids[i])
        x = t.masked_fill(self.ban, -torch.inf)
        best, j = x.max(0)
        assert torch.isfinite(best)
        hot = False
        if self.mode == "bounded":
            tail = s.text[-48:]
            if s.live:
                tail += s.model.processor.tokenizer.decode(
                    s.live, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
            # Adjacent Han characters after a quote or a name are permitted
            # only within training support. Retain arbitrary Unicode in general.
            hot = bool(han(tail[-12:]) >= 2)
            if not hot and (kind != 1 or v - best > self.strength):
                return z
        out = z.float().clone()
        out[i] = best
        out[j] = v
        # In case of a numerical tie, pick the legal winner unambiguously.
        out[:V].masked_fill_(self.ban, -torch.inf)
        self.trace.update(
            decisions=1,
            han=int(kind == 1),
            broken=int(kind == 2),
            repeated=int(hot),
            terminal=int(s.is_eof),
            opening=int(first),
        )
        return out
