# %%
# Python 3.14.6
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
class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)
    
    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx)

        if targets is None:
            loss = None
        else: 
            #Reshape the logits to fit the nn.module API
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.reshape(B * T)

            #Measures the quality of the logits with respect to the targets
            loss = F.cross_entropy(logits, targets)

        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        #idx is (B, T) array of indices for current context
        #B is the Batch Size
        #T is the Sequence Length
        #C is the Vocab Size
        for _ in range(max_new_tokens):
            #Get the prediction i.e. logits 
            logits, loss = self(idx) #Goes to the forward function
            #Focus on only the last time step
            logits = logits[:, -1, :]
            #Apply softmax to get the probabilities
            probs = F.softmax(logits, dim=1)
            #Sample the highest probability
            idx_next = torch.multinomial(probs, num_samples=1)
            #Concatenate
            idx = torch.cat((idx, idx_next), dim = 1)
        return idx

m = BigramLanguageModel(vocab_size)
logits, loss = m(xb, yb) 
print(logits.shape)
print(loss)
print(decode(m.generate(idx = torch.zeros((1,1), dtype=torch.long), max_new_tokens=100)[0].tolist())) #Prints Gibberish

#Create a Pytorch Optimizer
optimizer = torch.optim.AdamW(m.parameters(), lr=1e-3)

# %%
#Training the Bigram Model
batch_size = 32
for steps in range(10000):
    
    #sample a batch of data
    xb, yb = get_batch("train")

    #evaluate the loss
    logits, loss = m(xb,yb)
    optimizer.zero_grad(set_to_none=True) #Zero the grad because pytorch accumulate the gradient by default
    loss.backward()
    optimizer.step()

# %%
print(loss.item())
    

# %%
#Print after 10000 Epochs
print(decode(m.generate(idx = torch.zeros((1,1), dtype=torch.long), max_new_tokens=100)[0].tolist())) 
#Semi-Reasonable
# %%
