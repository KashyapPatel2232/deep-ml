import numpy as np

class MixedPrecision:
    def __init__(self, loss_scale=1024.0):
        # Initialize loss scaling factor
        self.loss_scale = loss_scale
    
    def forward(self, weights, inputs, targets):
        # Perform forward pass with float16, return scaled loss as a Python float
        weights = np.asarray(weights, dtype = np.float16)
        inputs = np.asarray(inputs, dtype = np.float16)
        targets = np.asarray(targets, dtype = np.float16)
        pred = inputs @ weights
        loss = float(np.mean((pred - targets)**2)) * self.loss_scale
        return loss
    
    def backward(self, gradients):
        # Unscale gradients and check for overflow, return as float32
        gradients = np.asarray(gradients, dtype = np.float32)
        grad_unscale = gradients / np.float32(self.loss_scale)
        if np.any(np.isnan(grad_unscale)) or np.any(np.isinf(grad_unscale)):
            return np.zeros_like(gradients, dtype = np.float32)
        return grad_unscale
            