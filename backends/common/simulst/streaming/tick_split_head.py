"""Standalone action weights on the last frame of a causal 400 ms block.
Both heads initially reproduce the two original control rows. Token generation
retains the unmodified distribution and input embedding tying throughout.
"""

from pathlib import Path
import json, hashlib
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import save_file, load_file

FIRST = 151644
EOT = 151645


class Gate(nn.Module):
    def __init__(self, rows, opts):
        super().__init__()
        assert tuple(rows.shape) == (2, 2048) and rows.dtype in (
            torch.bfloat16,
            torch.float32,
            torch.float16,
        )
        self.cfg = dict(opts)
        self.pair = nn.Parameter(rows.detach().float().clone())
        self.width = self.cfg["width"]
        if self.width:
            self.layer = nn.Sequential(
                nn.Linear(2048, self.width), nn.SiLU(), nn.Linear(self.width, 2, bias=False)
            )
            nn.init.zeros_(self.layer[-1].weight)
            self.layer.to(rows.device)

    def forward(self, state):
        k = self.cfg["pass_gradient"]
        if k != 1.0:
            state = state.detach() + (state - state.detach()) * k
        out = F.linear(state.float(), self.pair)
        if self.width:
            h = F.normalize(state.float(), dim=-1) * 2048**0.5
            out = out + self.layer(h).to(out.dtype)
        return out.float()

    def optim(self):
        groups = [dict(params=[self.pair], lr=self.cfg["pair_lr"], weight_decay=0.0)]
        if self.width:
            groups.append(
                dict(
                    params=list(self.layer.parameters()), lr=self.cfg["layer_lr"], weight_decay=0.01
                )
            )
        return groups

    def dump(self, root):
        t = Path(root) / "decision.safetensors"
        save_file({k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}, str(t))
        m = dict(
            options=self.cfg, sha=hashlib.sha256(t.read_bytes()).hexdigest(), read=EOT, write=FIRST
        )
        (t.parent / "decision.json").write_text(json.dumps(m, indent=1, sort_keys=True))


def build(w, cfg):
    d = Path(cfg["model"]["path"])
    p = d / "decision.json"
    src = w[FIRST : EOT + 1]
    if p.is_file():
        z = json.loads(p.read_bytes())
        a = d / "decision.safetensors"
        assert z["read"] == EOT and z["write"] == FIRST
        assert z["sha"] == hashlib.sha256(a.read_bytes()).hexdigest()
        net = Gate(src, z["options"])
        net.load_state_dict(load_file(str(a), device="cpu"), strict=True)
        return net
    spec = cfg.get("training", {}).get("split_policy")
    assert spec and spec["kind"] == "independent_gate_v1", d
    return Gate(src, spec)


def decide(x, model, last, eot):
    assert eot == EOT
    z = torch.full_like(x, -torch.inf, dtype=torch.float32)
    pair = model.native_gate(last.reshape(1, -1))[0]
    z[0] = pair[0]
    z[EOT] = pair[1]
    return z


def capture(model):
    driver = getattr(model.prefill, "__self__", None)
    # The accelerated prefill supplies the exact same final projection input.
    if hasattr(driver, "net") and hasattr(driver, "expected"):

        class Driver:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def obtain(self):
                return driver.readout_feature

        return Driver()

    class Tap:
        def hook(self, head, args):
            self.value = args[0][0, -1].detach()

        def __enter__(self):
            self.link = model.base.thinker.lm_head.register_forward_pre_hook(self.hook)
            return self

        def __exit__(self, *args):
            self.link.remove()

        def obtain(self):
            return self.value

    return Tap()


def test():
    import tempfile

    torch.set_num_threads(1)
    torch.manual_seed(109)
    for size in (0, 64):
        o = dict(
            width=size,
            kind="independent_gate_v1",
            pass_gradient=1.0,
            pair_lr=5.0e-6,
            layer_lr=0.00025,
        )
        base = torch.randn(2, 2048, requires_grad=True)
        x = torch.randn(128, 2048, requires_grad=True)
        g = Gate(base, o)
        assert torch.equal(g(x), F.linear(x, base)) and g.pair.data_ptr() != base.data_ptr()
        optim = torch.optim.AdamW(g.optim())
        v = F.cross_entropy(g(x), torch.arange(len(x)) % 2)
        v.backward()
        assert x.grad.abs().sum() > 0 and base.grad is None
        assert all(p.grad is not None for p in g.parameters())
        optim.step()
        assert not torch.equal(g(x), F.linear(x, base))
        with tempfile.TemporaryDirectory() as tmp:
            g.dump(tmp)
            copy = build(torch.zeros(EOT + 1, 1).expand(-1, 2048), dict(model=dict(path=tmp)))
            assert torch.equal(copy(x), g(x))
        print("CHECK_HEAD", size, sum(p.numel() for p in g.parameters()))


if __name__ == "__main__":
    test()
