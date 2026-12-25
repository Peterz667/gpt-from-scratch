# %%
# Python 3.14.6
# source .venv/bin/activate
#Hyperparameter
batch_size = 4
block_size = 8
max_iters = 3000
eval_interval = 300
vocab_size = 300
learning_rate = 1e-2
eval_iters = 200
n_embd = 32
#%%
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
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.sa_head = head(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
    
    def forward(self, idx, targets=None):
        tok_emb = self.token_embedding_table(idx) #(B,T,C)
        pos_emb = self.position_embedding_table(torch.arange(T)) #(T,C)
        x = tok_emb + pos_emb
        x = self.sa_head(x) #Apply the self attention mechanism
        logits = self.lm_head(x) #(B,T,vocab_size)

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
            idx_cond = idx[:, -block_size:]
            logits, loss = self(idx_cond) #Goes to the forward function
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
#Self-attention block for processing tokens
torch.manual_seed(1337)
B,T,C = 4,8,2
x = torch.randn(B,T,C)
x.shape

# %%
#Version 1: Averaging past context(inefficient)
xbow = torch.zeros((B,T,C))
for b in range(B):
    for t in range(T):
        xprev = x[b,:t+1] #All token up t N
        xbow[b,t] = torch.mean(xprev, 0)
# %%
#Version 2: Through Matrix Multiplication
wei = torch.tril(torch.ones(T,T))
wei = wei / wei.sum(1, keepdim=True)
xbow2 = wei @ x

# %%
#Version 3: Using Softmax
tril = torch.tril(torch.ones(T,T))
wei = torch.zeros(T,T)
wei = wei.masked_fill(tril == 0, float('-inf')) #Make all the upper triangle negative infinity
wei = F.softmax(wei, dim=1) #Row wise softMax
xbow3 = wei @ x #Same as Version 3
torch.allclose(xbow, xbow3)
# %%
#Version 4: Self-Attention
# torch.manual_seed(1337)
# B,T,C = 4,8,32 
# x = torch.randn(B,T,C)

# #A single Head performing self-attention
# head_size = 16
# key = nn.Linear(C, head_size, bias=False)
# query = nn.Linear(C, head_size, bias=False)
# value = nn.Linear(C, head_size, bias=False)
# k = key(x)
# q = key(x)
# wei = q @ k.transpose(-2, -1) * head_size**-0.5 #Ensure the weight is difused

# tril = torch.tril(torch.ones(T,T))
# #wei = torch.zeros((T,T)) #We do not want these tokens to be uniformed in self-attention
# wei = wei.masked_fill(tril == 0, float('-inf'))
# wei = F.softmax(wei, dim=-1)\

# v = value(x)
# out = wei @ v
# %%
class Head(nn.Module):
    """ one head for self attention"""

    def __init___(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        
    def forward(self, x):
        B,T,C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2,-1)*C**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        v = self.value(x)
        out = wei @ v
        return out
# %%
