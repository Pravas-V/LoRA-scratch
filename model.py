from transformers import GPT2LMHeadModel
from transformers import GPT2Tokenizer
import torch
import torch.nn.functional as F

def load_model(name : str = "gpt2", device : str = "cpu") -> tuple[GPT2LMHeadModel, GPT2Tokenizer]:
    """
    load a pretrained GPT-2 model and its tokenizer

    args:
        name: Hub id, e.g. "gpt2" or "gpt2-medium"
        device: "cpu", "mps" or "cuda"
    returns:
        (model, tok): GPT2LMHeadModel in eval mode on device, and its tokenizer
    """
    model = GPT2LMHeadModel.from_pretrained(name)
    model.to(device)
    model.eval()  # this is not needed
    tok = GPT2Tokenizer.from_pretrained(name)
    return model, tok

@torch.no_grad()
def generate(model, tok, prompt : str, max_new_tokens : int = 50, temperature : float = 1.0) -> str:
    """sample text from the model, one token at a time.

    args:
        model: gpt2lmheadmodel
        tok: its tokenizer
        prompt: starting text, e.g. "ROMEO:"
        max_new_tokens: how many tokens to add
        temperature: divides the logits; <1 is more predictable, >1 is more random
    returns:
        prompt + generated text, as one string
    """
    idx = torch.tensor([tok.encode(prompt)], device=model.device)
    for _ in range(max_new_tokens):
        back = idx[:, -1024:]
        log = model(back).logits
        last_pos = log[:, -1, :] / temperature
        probs = F.softmax(last_pos, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, nxt], dim=1)

    out = tok.decode(idx[0].tolist())
    return out




    