"""Test imports in a single environment before starting a large job."""

import argparse
import importlib
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    groups = {
        "gpu": "torch torchaudio transformers qwen_asr accelerate flash_attn safetensors soundfile yaml",
        "vad": "torch fireredvad kaldiio kaldi_native_fbank soundfile",
        "mask": "onnxruntime numpy",
        "eval": "omnisteval sacrebleu yaml",
        "teacher": "vllm",
        "alignment": "simalign jieba regex",
    }
    p.add_argument("component", choices=groups)
    a = p.parse_args()
    print(Path(sys.executable), sys.version.split()[0])
    for name in groups[a.component].split():
        m = importlib.import_module(name)
        print(name, getattr(m, "__version__", "OK"))
    if a.component == "gpu":
        import torch

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise SystemExit("Need a CUDA device with BF16 support")
        print(torch.cuda.get_device_name(0))


if __name__ == "__main__":
    main()
