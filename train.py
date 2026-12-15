import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

def compute_loss(model : GPT2LMHeadModel, x : torch.Tensor, y : torch.Tensor) -> torch.Tensor:
    """average next-token cross entropy loss over every position.

    args:
        model: gpt2lmheadmodel (with or without lora)
        x : input token ids, (B, T)
        y = target ids = x shifted left by one, (B, T)
    returns:
        scalar loss tensor, ()
    """
    logits : torch.Tensor = model(x).logits
    logits_flat = logits.flatten(0, 1)
    y_flat = y.reshape(-1)
    return F.cross_entropy(logits_flat, y_flat)




    
