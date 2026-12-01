
#%%
import os

# Configure deterministic GPU matrix operations before initializing CUDA.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
from fastait.ae import mlp_ae, conv_ae

# Require deterministic operations and disable convolution autotuning.
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False

device = "cuda" if torch.cuda.is_available() else "cpu"

# Create a small, repeatable input sequence.
torch.manual_seed(0)
images = torch.randn(24, 4, 4, device=device)

#%%
a = mlp_ae(images, latent_dim=3, epochs=2, batch_size=8, seed=42)
b = mlp_ae(images, latent_dim=3, epochs=2, batch_size=8, seed=42)

print("Shape:", a.shape)
print("Device:", a.device)
print("Finite values:", torch.isfinite(a).all().item())
print("Identical results:", torch.equal(a, b))

# %%
c = conv_ae(images, epochs=2, batch_size=8, seed=42)
d = conv_ae(images, epochs=2, batch_size=8, seed=42)

print("Shape:", c.shape)
print("Device:", c.device)
print("Finite values:", torch.isfinite(c).all().item())
print("Identical results:", torch.equal(c, d))
print("Identical results:", torch.equal(a, b))
# %%
