"""
Circuit Tracing: Attribution Graphs from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - run_with_cache
import torch

def run_with_cache(model, tokens):
    """
    Run a forward pass through the Transformer and cache all intermediate
    quantities required for circuit tracing and attribution graph analysis.

    Args:
        model: The provided Transformer model.
        tokens (torch.Tensor): Input token IDs of shape (B, T).

    Returns:
        dict: A cache containing:
            - embed: Initial residual stream before layer 0.
            - attn_denom: Layer-normalization denominators before attention.
            - pattern: Attention patterns for every layer.
            - resid_mid: Residual stream after attention, before the MLP.
            - mlp_out: MLP outputs for every layer.
            - resid_final: Final residual stream after all layers.
            - final_denom: Final layer-normalization denominator.
            - logits: Model output logits.
    """
    cache = {
        "embed": None,
        "attn_denom": [],
        "pattern": [],
        "resid_mid": [],
        "mlp_out": [],
        "resid_final": None,
        "final_denom": None,
        "logits": None,
    }

    # Cache all intermediate computations without tracking gradients.
    with torch.no_grad():

        # Initial residual stream: token embeddings + positional embeddings.
        x = model.embed(tokens)
        cache["embed"] = x

        # Execute each Transformer layer.
        for l in range(model.n_layers):

            # Normalize the residual stream before attention.
            attn_denom = norm_denominator(x)
            n = center(x) / attn_denom

            # Compute and cache the causal attention pattern.
            pattern = model.attention_pattern(l, n)
            cache["attn_denom"].append(attn_denom)
            cache["pattern"].append(pattern)

            # Apply the attention output to the residual stream.
            attn_out = model.attention_output(l, n, pattern)
            x = x + attn_out

            # Record the residual stream at the MLP read point.
            cache["resid_mid"].append(x)

            # Compute and cache the MLP output.
            mlp_out = model.mlp(l, x)
            cache["mlp_out"].append(mlp_out)

            # Add the MLP output to the residual stream.
            x = x + mlp_out

        # Record the final residual stream after all Transformer layers.
        cache["resid_final"] = x

        # Apply final normalization and compute output logits.
        cache["final_denom"] = norm_denominator(x)
        final_norm = center(x) / cache["final_denom"]
        cache["logits"] = model.unembed(final_norm)

    return cache

# Step 2 - jumprelu
class JumpReLUFunction(torch.autograd.Function):
    """
    JumpReLU activation with a straight-through gradient estimator.

    Forward:
        JumpReLU(z) = z * H(z - threshold)

    Backward:
        Uses surrogate derivatives for both z and threshold.
    """

    @staticmethod
    def forward(ctx, z, threshold, bandwidth):
        """Apply the exact JumpReLU activation."""
        # Convert a scalar threshold into a tensor when necessary.
        threshold_is_tensor = isinstance(threshold, torch.Tensor)

        if threshold_is_tensor:
            theta = threshold
        else:
            theta = torch.as_tensor(
                threshold,
                dtype=z.dtype,
                device=z.device
            )

        # Save tensors and metadata for the backward pass.
        ctx.save_for_backward(z, theta)
        ctx.z_shape = z.shape
        ctx.threshold_shape = theta.shape
        ctx.threshold_is_tensor = threshold_is_tensor
        ctx.bandwidth = bandwidth

        # Exact forward pass: z * H(z - threshold).
        return z * (z > theta).to(dtype=z.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        """Compute the straight-through pseudo-gradients."""
        z, theta = ctx.saved_tensors
        bandwidth = ctx.bandwidth

        # Broadcast inputs to their common shape.
        z_b, theta_b = torch.broadcast_tensors(z, theta)

        # Normalized distance from the threshold.
        u = (z_b - theta_b) / bandwidth

        # Heaviside step function: H(z - threshold).
        step = (z_b > theta_b).to(dtype=z_b.dtype)

        # Rectangle kernel: K(u) = 1 when |u| < 1/2, else 0.
        kernel = (u.abs() < 0.5).to(dtype=z_b.dtype)

        # Common term in the pseudo-derivatives.
        surrogate = (theta_b / bandwidth) * kernel

        # Pseudo-derivative with respect to z:
        # H(z - threshold) + (threshold / bandwidth) * K(u).
        grad_z = grad_output * (step + surrogate)

        # Pseudo-derivative with respect to threshold:
        # -(threshold / bandwidth) * K(u).
        grad_threshold = -grad_output * surrogate

        # Account for broadcasting by reducing gradients to
        # the original input shapes.
        grad_z = grad_z.sum_to_size(ctx.z_shape)

        if ctx.threshold_is_tensor:
            grad_threshold = grad_threshold.sum_to_size(
                ctx.threshold_shape
            )
        else:
            grad_threshold = None

        return grad_z, grad_threshold, None


def jumprelu(z, threshold, bandwidth=1.0):
    """
    Apply JumpReLU with a straight-through gradient estimator.

    Args:
        z (torch.Tensor): Input activation tensor.
        threshold (torch.Tensor or float): Activation threshold.
        bandwidth (float): Width parameter controlling the surrogate
            gradient region. Defaults to 1.0.

    Returns:
        torch.Tensor: JumpReLU activations with custom gradients.
    """
    if bandwidth <= 0:
        raise ValueError("bandwidth must be positive.")

    return JumpReLUFunction.apply(z, threshold, bandwidth)

