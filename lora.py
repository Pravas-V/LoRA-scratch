import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel

class LoRALinear(nn.Module):
    """wrap a frozen gpt-2 conv1d layer and add a trainable low-rank update.

    out = base(x) + (x @ A @ B) * scale
    only adds A and B, freezing is done by apply_lora
    assumes base.weight is (in, out), like gpt-2's conv1d (not nn.Linear)

    args:
        base: layer to wrap, e.g. block.attn.c_attn, weight (768, 2304)
        r: rank, the width of the bottleneck; A is (in, r), B is (r, out)
        alpha: strength of the update; scale = alpha / r
    """
    def __init__(self, base : nn.Module, r: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base
        in_f, out_f = base.weight.shape
        self.A = nn.Parameter(torch.randn(in_f, r, device=base.weight.device) * 0.01)
        self.B = nn.Parameter(torch.zeros(r, out_f, device=base.weight.device))
        self.scale = alpha / r

    def forward(self, x : torch.Tensor) -> torch.Tensor:
        frozen_path = self.base(x)
        lora_path = x @ self.A @ self.B * self.scale
        return frozen_path + lora_path

def apply_lora(model : GPT2LMHeadModel, r: int = 8, alpha:int = 16):
    """freeze all of gpt-2, then wrap each block's c_attn with LoRALinear.

    after this, only the A and B matrices train (12 x 24,576 = 294,912 params).

    args:
        model: gpt2lmheadmodel from load_model
        r: rank for every LoRALinear
        alpha: strength for every LoRALinear
    returns:
        the same model, modified in place
    """
    for p in model.parameters():
        p.requires_grad = False
    for block in model.transformer.h:
        block.attn.c_attn = LoRALinear(block.attn.c_attn, r, alpha)
    return model
    
        



    



