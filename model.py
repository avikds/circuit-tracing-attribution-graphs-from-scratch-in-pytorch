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

