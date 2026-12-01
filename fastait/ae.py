import torch
from torch import nn

import fastait.validate
import fastait.data

class _MLPAE(nn.Module):
    """Fully connected autoencoder with a mirrored decoder."""
    def __init__(self, input_dim, latent_dim, hidden_dims=(20, 12)):
        super().__init__()

        dims = (input_dim, *hidden_dims, latent_dim)
        self.encoder = nn.Sequential()
        self.decoder = nn.Sequential()

        for i, (n_in, n_out) in enumerate(zip(dims, dims[1:])):
            self.encoder.append(nn.Linear(n_in, n_out))
            if i < len(dims) - 2:
                self.encoder.append(nn.ReLU())

        dims = tuple(reversed(dims))
        for i, (n_in, n_out) in enumerate(zip(dims, dims[1:])):
            self.decoder.append(nn.Linear(n_in, n_out))
            if i < len(dims) - 2:
                self.decoder.append(nn.ReLU())

    def forward(self, x):
        """Return reconstruction and latent features for pixel time series."""
        latent = self.encoder(x)
        reconstruction = self.decoder(latent)
        return reconstruction, latent

def _conv_block(in_channels, out_channels, transpose=False):
    """Convolution followed by ReLU, preserving temporal length."""
    conv = nn.ConvTranspose1d if transpose else nn.Conv1d
    return nn.Sequential(
        conv(in_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(),
    )


class _ConvAE(nn.Module):
    """Temporal convolutional autoencoder with three pooling stages."""
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            _conv_block(1, 16),
            _conv_block(16, 16),
            nn.MaxPool1d(2),
            _conv_block(16, 32),
            _conv_block(32, 32),
            nn.MaxPool1d(2),
            _conv_block(32, 64),
            _conv_block(64, 64),
            nn.MaxPool1d(2),
            *[_conv_block(64, 64) for _ in range(4)],
        )

        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            _conv_block(64, 64, transpose=True),
            _conv_block(64, 64, transpose=True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            _conv_block(64, 64, transpose=True),
            _conv_block(64, 64, transpose=True),
            nn.Upsample(scale_factor=2, mode="nearest"),
            _conv_block(64, 32, transpose=True),
            _conv_block(32, 32, transpose=True),
            _conv_block(32, 16, transpose=True),
            _conv_block(16, 16, transpose=True),
            nn.ConvTranspose1d(16, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        """Return reconstruction and encoded temporal features."""
        z = self.encoder(x)
        return self.decoder(z), z


def _fit(model, pixels, epochs, batch_size, lr):
    """Train the model in place using shuffled batches, Adam, and MSE loss."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()

    for _ in range(epochs):
        indices = torch.randperm(len(pixels), device=pixels.device)

        for batch_indices in indices.split(batch_size):
            batch = pixels[batch_indices]
            optimizer.zero_grad()
            reconstruction, latent = model(batch)
            loss = nn.functional.mse_loss(reconstruction, batch)
            loss.backward()
            optimizer.step()

def _latent_maps(model, pixels, height, width, batch_size):
    """Encode pixels in batches and reshape features into spatial maps."""
    model.eval()
    chunks = []

    with torch.no_grad():
        for batch in pixels.split(batch_size):
            latent = model.encoder(batch)
            # MLP latent: (B, latent_dim), keep all components.
            # CNN latent: (B, channels, encoded_length), average channels as in the reference framework.
            if latent.ndim == 3:
                latent = latent.mean(dim=1)
            chunks.append(latent)

    return torch.cat(chunks).T.reshape(-1, height, width)

def _set_random_seed(seed):
    """Seed PyTorch globally and configure cuDNN for deterministic execution."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False  

def mlp_ae(images, hidden_dims=(128, 64), latent_dim=32, epochs=100, batch_size=1000, lr=5e-3, seed=42):
    """
    Train an MLP autoencoder on pixel time series and return spatial latent maps.

    Each call trains a new model using Adam and mean squared reconstruction error.
    Pixel time series are standardized independently across time before training.

    Args:
        images (torch.Tensor): Floating-point tensor of shape (N, H, W), where
            N is the number of frames and H, W are the spatial dimensions.
        hidden_dims (tuple of int, optional): Encoder hidden layer sizes.
            The decoder uses the reversed sizes. Defaults to (128, 64).
        latent_dim (int, optional): Number of latent components. Defaults to 32.
        epochs (int, optional): Number of training epochs. Defaults to 100.
        batch_size (int, optional): Number of pixel time series per training
            and inference batch. Defaults to 1000.
        lr (float, optional): Adam learning rate. Defaults to 5e-3.
        seed (int or None, optional): PyTorch random seed. If None, random state
            and backend settings are left unchanged. Defaults to 42 to force deterministic behavior.

    Returns:
        torch.Tensor: Latent maps of shape (latent_dim, H, W), on the same device
            and with the same dtype as images, without gradient tracking.

    Raises:
        ValueError: If images is not three-dimensional or floating-point.

    Notes:
        Returned maps are latent features, not reconstructed frames. The trained model is not returned.
        Setting seed updates the global PyTorch random state and enables
        deterministic cuDNN behavior while disabling cuDNN benchmarking.
    """
    fastait.validate.validate_images(images)

    N, H, W = images.shape        # (time/frames, height, width)

    # Flatten spatial dimensions and transpose -> shape (H * W, N).
    pixels = images.detach().reshape(N, H * W).T

    # Normalization: Standardize each pixel across time (temporal mean=0, std=1).
    mean = pixels.mean(dim=1, keepdim=True)
    std = pixels.std(dim=1, keepdim=True, correction=0)
    eps = torch.finfo(pixels.dtype).eps
    pixels = (pixels - mean) / std.clamp_min(eps)

    if seed is not None:
        _set_random_seed(seed)

    model = _MLPAE(N, latent_dim, hidden_dims=hidden_dims).to(
        device=images.device, dtype=images.dtype
    )
    _fit(model, pixels, epochs, batch_size, lr)

    return _latent_maps(model, pixels, H, W, batch_size)

def conv_ae(images, epochs=50, batch_size=100, lr=1e-3, seed=42):
    """
    Train a Conv1D autoencoder on pixel time series and return spatial latent maps.

    Each call trains a new model using Adam and mean squared reconstruction error.
    Each frame is min-max normalized to [0, 1] before training. Three temporal
    pooling stages reduce the encoded time dimension by a factor of eight.

    Args:
        images (torch.Tensor): Floating-point tensor of shape (N, H, W), where
            N is at least 8 and a multiple of 8, and H, W are spatial dimensions.
        epochs (int, optional): Number of training epochs. Defaults to 50.
        batch_size (int, optional): Number of pixel time series per training
            and inference batch. Defaults to 100.
        lr (float, optional): Adam learning rate. Defaults to 1e-3.
        seed (int or None, optional): PyTorch random seed. If None, random state
            and backend settings are left unchanged. Defaults to 42 to force deterministic behavior.

    Returns:
        torch.Tensor: Latent maps of shape (N // 8, H, W), obtained by averaging
            the encoder channels. Uses the same device and dtype as images,
            without gradient tracking.

    Raises:
        ValueError: If images is not three-dimensional or floating-point,
            or N is less than 8 or not a multiple of 8.

    Notes:
        Returned maps are latent features, not reconstructed frames. The trained model is not returned.
        Setting seed updates the global PyTorch random state and enables
        deterministic cuDNN behavior while disabling cuDNN benchmarking.
    """
    fastait.validate.validate_images(images)
    N, H, W = images.shape        # (time/frames, height, width)

    if N < 8 or N % 8 != 0:
        raise ValueError("The number of frames must be a positive multiple of 8.")

    # Normalization: Min-max per frame to [0, 1] range, avoiding division by zero.
    images = fastait.data.normalize_minmax(images)

    pixels = images.detach().reshape(N, H * W).T.unsqueeze(1)

    if seed is not None:
        _set_random_seed(seed)

    model = _ConvAE().to(device=images.device, dtype=images.dtype)
    _fit(model, pixels, epochs, batch_size, lr)

    return _latent_maps(model, pixels, H, W, batch_size)