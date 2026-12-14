from transformers import GPT2LMHeadModel
from transformers import GPT2Tokenizer

def load_model(name : str = "gpt2", device : str = "cpu"):
    """
    load a pretrained GPT-2 model and its tokenizer

    Args:
        name: Hub id, e.g. "gpt2" or "gpt2-medium"
        device: "cpu", "mps" or "cuda"
    Returns:
        (model, tok): GPT2LMHeadModel in eval mode on device, and its tokenizer
    """
    model = GPT2LMHeadModel.from_pretrained(name)
    model.to(device)
    model.eval()  # this is not needed
    tok = GPT2Tokenizer.from_pretrained(name)
    return model, tok

    