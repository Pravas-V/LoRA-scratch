import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel
from data import get_batch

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


def train(model : GPT2LMHeadModel, train_data : torch.Tensor, batch_size : int = 8, block_size : int = 256, steps : int = 500, lr : float = 1e-3, log_every : int = 25) -> tuple[list[float], list[float]]:
    """fine-tune the model on random chunks of train_data.

    only params with requires_grad=True are updated (just A and B when lora
    is applied). the initial loss is measured with dropout off; training
    runs with dropout on, and the model is left in eval mode at the end.

    args:
        model: gpt2lmheadmodel (with or without lora)
        train_data: all tokenized training text, (N,)
        batch_size: sequences per step, B
        block_size: tokens per sequence, T (max 1024 for gpt-2)
        steps: number of optimizer updates
        lr: learning rate
        log_every: print the untrained loss first, then the loss averaged
            over the last log_every steps, every log_every steps
    returns:
        losses: loss at every step (initial loss first), length steps + 1
        average_losses: initial loss, then the running average at each log
    """
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr)
    x, y = get_batch(train_data, batch_size, block_size)
    with torch.no_grad():
        initial_loss = compute_loss(model, x, y).item()
    print(f'step {0:4d} | loss {initial_loss:.3f}  (untrained)')
    losses = [initial_loss]
    average_losses = [initial_loss]  # less noisy estimate of loss
    model.train()  # turns on droupout (use only wen training)
    for step in range(steps):
        x, y = get_batch(train_data, batch_size, block_size)
        loss = train_step(model, optimizer, x, y)
        losses.append(loss)
        if (step + 1) % log_every == 0:
            history = losses[-log_every:]
            l = sum(history) / len(history)
            average_losses.append(l)
            print(f'step {step + 1:4d} | avg loss {l:.3f}')

    model.eval()  # turn off dropout after training is done
    return losses, average_losses


@torch.no_grad()
def estimate_loss(model: GPT2LMHeadModel, data: torch.Tensor, batch_size: int = 8, block_size: int = 256, iters: int = 20) -> float:
    """average loss over several random batches, with dropout off and no grads.

    args:
        model: gpt2lmheadmodel (with or without lora)
        data: token ids to evaluate on, (N,), e.g. train_data or val_data
        batch_size: sequences per batch, B
        block_size: tokens per sequence, T
        iters: number of batches to average over
    returns:
        mean loss as a python float
    """
    model.eval()  # turns dropout off
    losses = []
    for _ in range(iters):
        x, y = get_batch(data, batch_size, block_size)
        losses.append(compute_loss(model, x, y).item())
        
    return sum(losses) / len(losses)
