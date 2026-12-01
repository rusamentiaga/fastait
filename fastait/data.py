import torch
import fastait.validate

def _normalize_range(images, low, high):
    """
    Scale input values to [0, 1] using broadcastable bounds.

    Args:
        images (torch.Tensor): Input floating-point tensor.
        low (torch.Tensor): Lower bounds of each frame, broadcastable to the input shape.
        high (torch.Tensor): Upper bounds of each frame, broadcastable to the input shape.

    Returns:
        torch.Tensor: Normalized tensor of the same shape, clipped to [0, 1].
    """
    eps = torch.finfo(images.dtype).eps
    return ((images - low) / (high - low + eps)).clamp(0, 1)


def normalize_minmax(images: torch.Tensor) -> torch.Tensor:
    """
    Normalize each frame independently to [0, 1] using its minimum and maximum.

    Args:
        images (torch.Tensor): Input tensor of shape (N, H, W).

    Returns:
        torch.Tensor: Normalized tensor of the same shape as input, clipped to [0, 1].
    """
    fastait.validate.validate_images(images)

    low = images.amin(dim=(1, 2), keepdim=True)
    high = images.amax(dim=(1, 2), keepdim=True)
    return _normalize_range(images, low, high)

def normalize_percentile(images: torch.Tensor, percentile_low: float, percentile_high: float) -> torch.Tensor:
    """
    Normalizes each image in a tensor of shape (N, H, W) to the range [0, 1] based on the
    specified lower and upper percentiles.
    
    Args:
        images (torch.Tensor): Input tensor of shape (N, H, W).
        percentile_low (float): Lower percentile (0-100) for normalization.
        percentile_high (float): Upper percentile (0-100) for normalization.
    
    Returns:
        torch.Tensor: Normalized tensor of the same shape as input, clipped to [0, 1].
    """
    # Validate input tensor
    fastait.validate.validate_images(images)

    flat = images.reshape(images.shape[0], -1) # (N, H*W)
    low = torch.quantile(flat, percentile_low / 100, dim=1, keepdim=True) # (N, 1)
    high = torch.quantile(flat, percentile_high / 100, dim=1, keepdim=True) # (N, 1)
    return _normalize_range(images, low.unsqueeze(-1), high.unsqueeze(-1))


def extract_cooling(images: torch.Tensor) -> torch.Tensor:
    """
    Extract cooling from a stack of images by thresholding the mean pixel value.

    Args:
        images (torch.Tensor): Tensor of shape (N, H, W)
    """
    fastait.validate.validate_images(images)

    mean_per_image = images.mean(dim=(1, 2))
    max_index = mean_per_image.argmax().item()
    if max_index + 1 >= images.shape[0]:
        raise ValueError("No cooling data found after the peak mean pixel value.")

    return images[max_index+1:]

def extract_heating(images: torch.Tensor, threshold = 0.01) -> torch.Tensor:
    """
    Extract heating from a stack of images by thresholding the mean pixel value.

    Args:
        images (torch.Tensor): Tensor of shape (N, H, W)
    """
    fastait.validate.validate_images(images)

    mean_per_image = images.mean(dim=(1, 2))
    
    endpos =  mean_per_image.argmax().item()
    dif = torch.abs(torch.diff(mean_per_image))

    mask = dif > threshold
    above = torch.nonzero(mask, as_tuple=False)
    print(f"Found {above.numel()} change points above threshold {threshold}.")
    print(dif[0:10])
    print(above[0:10])

    startpos = above[0].item() if above.numel() > 0 else 0
    print(f"Extracted heating from index {startpos} to {endpos}, total {endpos - startpos} images.")
    
    return images[startpos:endpos]
