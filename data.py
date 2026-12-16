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


def get_batch(data : torch.Tensor, batch_size : int, block_size : int) -> tuple[torch.Tensor, torch.Tensor]:
    """get a random batch of chunks and their next-token targets.

    args:
        data: token ids, (N,)
        batch_size: number of chunks per batch, B
        block_size: tokens per chunk, T
    returns:
        x: input chunks, (B, T)
        y: the same chunks shifted one token ahead, (B, T)
    """

    ix = torch.randint(len(data) - block_size, (batch_size, ))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    return x, y


