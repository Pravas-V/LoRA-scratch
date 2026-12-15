import torch
from transformers import GPT2Tokenizer

def load_data(path : str, tok : GPT2Tokenizer, val_frac : float = 0.1) -> tuple[torch.Tensor, torch.Tensor]:
    """tokenize and split data into train and validation

    args:
        path: path to the text file, e.g. "data/shakespeare.txt
        tok: gpt-2 tokenizer from load_model()
        val_frac: fraction of tokens held out for validation
    returns:
        train_data: token ids the model trains on, (N_train, )
        val_data: held-out token ids, never trained on, (N_val, )
    """
    with open(path, encoding="utf-8") as f:
        text = f.read()

    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int(len(ids) * (1 - val_frac))
    train_data = ids[:n]
    val_data = ids[n:]

    return train_data, val_data

