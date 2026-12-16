import torch
import torch.nn.functional as F

def area_normalized_loss(mask, pred, target, epsilon=1e-6):
    """
    Area-normalized MSE loss to handle regions of different sizes.

    Args:
        mask (torch.Tensor): Binary mask identifying the region of interest.
        pred (torch.Tensor): Predicted values.
        target (torch.Tensor or float): Target values.
        epsilon (float): Small value to avoid division by zero.

    Returns:
        torch.Tensor: Normalized loss value.
    """
    return torch.sum(mask * torch.pow(pred - target, 2)) / (torch.sum(mask) + epsilon)

def get_spatial_gradient(tensor):
    """
    Computes the spatial gradient (sum of absolute dx and dy) of a tensor.

    Args:
        tensor (torch.Tensor): Input tensor of shape (B, C, H, W).

    Returns:
        torch.Tensor: Gradient magnitude map.
    """
    dy = tensor[:, :, 1:, :] - tensor[:, :, :-1, :]
    dx = tensor[:, :, :, 1:] - tensor[:, :, :, :-1]
    dy = F.pad(dy, (0, 0, 0, 1))
    dx = F.pad(dx, (0, 1, 0, 0))
    return torch.abs(dx) + torch.abs(dy)
