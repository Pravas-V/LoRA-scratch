# lora-scratch

lora written by hand in torch, used to fine-tune gpt-2 (124M) on shakespeare. Hugging Face is only used to load the pretrained weights and tokenizer. the lora layer, the training loop, the loss and the data pipeline are all my own (no `Trainer`, no `peft`).

## results

| | trainable params | train loss | val loss |
|---|---|---|---|
| gpt-2, untrained on shakespeare | - | 4.46 | - |
| gpt-2 + lora (r=8, 500 steps) | 294,912 (0.24%) | 3.58 | 3.49 |

val is not higher than train, so it isn't memorising. the loss flattens around 3.6: that's the limit of this setup (r=8, only `c_attn` wrapped, 500 steps), not overfitting.

**before**, prompt `ROMEO:`:
```
ROMEO: Joy Division 4 Definitive Edition $16.99 for members and $19.99 for members ...
```
gpt-2 was trained on web pages, so to it "ROMEO:" looks like a product listing.

**after**:
```
ROMEO:
Come rivall thy majesty with mine.

EUGENE:
Hark to thy haughty goodness and good sense.
On a reconciliation very pleasant.

MONTAGNE:
For my vain gesture, for thy nobility
...
```
"MONTAGNE" and "EUGENE" aren't in the dataset. it picked up the style, it didn't copy lines.

## files

- `model.py`: `load_model` (gpt-2 + tokenizer onto a device), `generate` (my own sampling loop)
- `lora.py`: `LoRALinear`, `apply_lora`
- `train.py`: `compute_loss`, `train_step`, `train`, `estimate_loss`
- `data.py`: `load_data` (tokenize + train/val split), `get_batch`
- `explore.ipynb`: where everything gets run

## lora

a full fine-tune changes every weight. lora freezes them and learns a small correction next to each wrapped layer:

```
out = x @ W + (x @ A @ B) * scale
```

- `W` `(768, 2304)` is gpt-2's frozen q/k/v projection (`c_attn`), 1.77M numbers
- `A` `(768, 8)` and `B` `(8, 2304)` are trainable, 24,576 numbers (~1.4% of `W`)
- `A @ B` has the same shape as `W`, but it's built from two thin matrices. so it can only change `W` in 8 directions (rank 8)
- `B` starts at zero, so at step 0 the model is exactly gpt-2. `A` starts small and random. if both were zero, their gradients would both be zero and nothing would learn
- `scale = alpha / r`. it keeps the size of the update steady when you change `r`

the two paths run side by side, not one after the other. `x` goes into both and the outputs are added.

`apply_lora` freezes the whole model, then swaps each block's `c_attn` for a `LoRALinear` that wraps it. attention calls `self.c_attn(x)` by name, so it runs the wrapper without any change to Hugging Face's code. 12 blocks × 24,576 = 294,912 trainable params out of 124,439,808.

gpt-2's `Conv1D` is a linear layer with its weight stored `(in, out)`. torch's `nn.Linear` stores `(out, in)`, so `LoRALinear` only works on gpt-2 style layers as written.

## training

- loss: next-token cross entropy at every position. logits `(B, T, 50257)` → `(B·T, 50257)`, targets `(B, T)` → `(B·T,)`
- `train_step`: zero grads → forward → backward → step. returns `loss.item()` so no graph is kept alive
- `train`: measures the untrained loss (dropout off, no grads), trains with dropout on, logs a running average, ends in eval mode
- `estimate_loss`: average over 20 random batches, for a less noisy train vs val number
- adamw, lr 1e-3, batch 8, block size 256, 500 steps, on an m-series mac (`mps`)

lora saves memory, not much time. adam only keeps state for 294k params instead of 124M. but forward still runs the whole model, and backward still has to push gradients through every frozen layer to reach the `A` and `B` in early blocks. it only skips the weight-gradient half.

## data

tiny shakespeare from Karpathy's char-rnn repo: https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare

saved as `data/shakespeare.txt` (gitignored). ~1.1M characters → 338,024 gpt-2 tokens. the last 10% is held out as val, split by position so it's a continuous stretch the model never trains on.


