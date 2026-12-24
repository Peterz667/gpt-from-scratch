import torch
import torch.nn as nn
from torch.nn import functional as F

#1.Setup: Creating Our Data
N = 10
D_in = 1
D_out = 1
learning_rate = 0.1

X = torch.randn(N, D_in)
true_W = torch.tensor([[2.0]])
true_b = torch.tensor(1.0)
y_true = X @ true_W + true_b + torch.randn(N, D_out)*0.1 # Add a little noise

#2.The Parameters: The models brain
W = torch.randn(D_in, D_out, requires_grad = True)
b = torch.randn(1, requires_grad = True)

#3. The Implementation: From Math to Code
#Forward Pass
y_hat = X @ W + b
error = y_hat - y_true
squared_error = error ** 2
loss = squared_error.mean()

#4. Backward Pass
# Calculate gradients for all parameters with requires_grad = True
loss.backward()

#5. Update
W = W - learning_rate * W.grad 
b = b - learning_rate * b.grad

