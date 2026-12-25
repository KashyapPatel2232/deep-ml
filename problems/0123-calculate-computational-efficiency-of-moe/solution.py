from tinygrad.tensor import Tensor

def compute_efficiency(n_experts, k_active, d_in, d_out) -> Tensor:
    """
    Calculate computational savings of MoE vs. dense layer.

    Args:
        n_experts: Total number of experts
        k_active: Number of active experts (sparsity)
        d_in: Input dimension
        d_out: Output dimension

    Returns:
        Percentage savings in FLOPs (Tensor)
    """
    return Tensor((1 - (k_active * d_in * d_out)/(n_experts * d_in * d_out))* 100)