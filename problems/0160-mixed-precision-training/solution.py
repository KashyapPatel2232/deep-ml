from tinygrad.tensor import Tensor
from tinygrad import dtypes

class MixedPrecision:
    def __init__(self, loss_scale: float = 1024.0):
        self.loss_scale = loss_scale

    def forward(self, weights: Tensor, inputs: Tensor, targets: Tensor) -> float:
        w16 = weights.cast(dtypes.float16)
        x16 = inputs.cast(dtypes.float16)
        t16 = targets.cast(dtypes.float16)

        predictions = x16 @ w16
        mse_loss = ((predictions - t16) ** 2).mean()

        return float(mse_loss.item()) * self.loss_scale

    def backward(self, gradients: Tensor) -> Tensor:
        has_nan = (gradients != gradients).any().item()
        has_inf = (gradients.abs() == float("inf")).any().item()
        if has_nan or has_inf:
            return Tensor.zeros(*gradients.shape, dtype=dtypes.float32)

        return gradients.cast(dtypes.float32) / self.loss_scale