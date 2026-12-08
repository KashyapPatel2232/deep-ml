import torch

class MixedPrecision:
    def __init__(self, loss_scale: float = 1024.0):
        self.loss_scale = loss_scale

    def forward(self, weights: torch.Tensor, inputs: torch.Tensor, targets: torch.Tensor) -> float:
        w16 = weights.to(torch.float16)
        x16 = inputs.to(torch.float16)
        t16 = targets.to(torch.float16)

        predictions = x16 @ w16
        mse_loss = torch.mean((predictions - t16) ** 2)

        return float(mse_loss.item()) * self.loss_scale

    def backward(self, gradients: torch.Tensor) -> torch.Tensor:
        if not torch.isfinite(gradients).all():
            return torch.zeros_like(gradients, dtype=torch.float32)

        return gradients.to(torch.float32) / self.loss_scale