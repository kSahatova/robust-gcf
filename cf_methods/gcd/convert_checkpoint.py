"""Extract the EMA weights of a DiffAE Lightning checkpoint into a safetensors file (run once).

    python cf_methods/gcd/convert_checkpoint.py outputs/gcd/celeba128_autoenc.ckpt
    python cf_methods/gcd/convert_checkpoint.py outputs/gcd/chexpert224_autoenc.ckpt

Writes the same name with the suffix .safetensors. Only tensors are read (weights_only=True), so
no code stored in the checkpoint is executed.
"""
import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

EMA_PREFIX = "ema_model."


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()

    state_dict = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    ema_weights = {name[len(EMA_PREFIX):]: tensor.clone().contiguous()
                   for name, tensor in state_dict.items() if name.startswith(EMA_PREFIX)}
    if not ema_weights:
        raise ValueError(f"no '{EMA_PREFIX}*' weights in {args.checkpoint}")
    out = args.checkpoint.with_suffix(".safetensors")
    save_file(ema_weights, str(out))
    print(f"{len(ema_weights)} tensors, {sum(t.numel() for t in ema_weights.values()) / 1e6:.1f}M values -> {out}")


if __name__ == "__main__":
    main()
