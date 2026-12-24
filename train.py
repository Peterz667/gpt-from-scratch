import torch
import torch.nn as nn
from torch.nn import functional as F

with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text))) #set() gets the set of all the unique characters that exists in the dataset
vocab_size = len(chars) #vocabulary size
stoi = {ch: i for i, ch in enumerate(chars)} #encoding
itos = {i: ch for i, ch in enumerate(chars)} #decoding

def encode(s):
    return [stoi[c] for c in s] #takes a string, outputs a list of integers

def decode(tokens):
    return ''.join(itos[i] for i in tokens) #takes a list of integers, outputs a string

data = torch.tensor(encode(text), dtype=torch.long) #encodes shakespeares and wrap it in a tensor
n = int(0.9 * len(data))
train_data = data[:n] #First 90% characters are training data
val_data = data[n:]

block_size = 8
batch_size = 4

def get_batch(split):
    data = train_data if split == "train" else val_data

    ix = torch.randint(
        len(data) - block_size,
        (batch_size,)
    )

    x = torch.stack([
        data[i:i+block_size] for i in ix
    ])

    y = torch.stack([
        data[i+1:i+block_size+1] for i in ix
    ])

    return x, y

xb, yb = get_batch("train")
class BigramLanguageModel(nn.Model):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)
    
    def forward(self, idx, targets):
        logits = self.token_embedding_table(idx)

        return logits

m = BigramLanguageModel(vocab_size)
out = m(xb, yb) #corresponds to (idx, targets) respectfully in the forward step
print(out.shape)

    