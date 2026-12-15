import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

def compute_loss(model : GPT2LMHeadModel, x : torch.Tensor, y : torch.Tensor) -> torch.Tensor:
    """average next-token cross entropy loss over every position.

    args:
        model: gpt2lmheadmodel (with or without lora)
        x: input token ids, (B, T)
        y: target ids = x shifted left by one, (B, T)
    returns:
        scalar loss tensor, ()
    """
    logits : torch.Tensor = model(x).logits
    logits_flat = logits.flatten(0, 1)
    y_flat = y.reshape(-1)
    return F.cross_entropy(logits_flat, y_flat)


def train_step(model : GPT2LMHeadModel, optimizer : torch.optim.Optimizer, x : torch.Tensor, y : torch.Tensor) -> float:
    """run one training step on a single batch.

    clears grads, runs the forward pass, backprops, and updates the
    trainable params (only A and B when lora is applied).

    args:
        model: gpt2lmheadmodel (with or without lora)
        optimizer: updates the params it was given
        x: input token ids, (B, T)
        y: target ids = x shifted left by one, (B, T)
    returns:
        loss for this batch as a python float, averaged over all B*T positions
    """
    optimizer.zero_grad()
    loss = compute_loss(model, x, y)
    loss.backward()
    optimizer.step()
    return loss.item()




    
