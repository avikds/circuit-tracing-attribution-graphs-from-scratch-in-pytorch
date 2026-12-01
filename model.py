"""
Circuit Tracing: Attribution Graphs from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - run_with_cache
import torch

def center(x):
    """Subtract the mean over the last dimension."""
    return x - x.mean(dim=-1, keepdim=True)


def norm_denominator(x, eps=1e-5):
    """Calculate the layer normalization denominator."""
    return (center(x).pow(2).mean(dim=-1, keepdim=True) + eps).sqrt()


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

# Step 3 - CrossLayerTranscoder
import math
import torch.nn as nn


class CrossLayerTranscoder(nn.Module):
    """
    Cross-Layer Transcoder (CLT).

    Features at source layer s read the residual stream from that layer
    and can write to the MLP outputs of layer s and every subsequent
    layer. When cross_layer=False, each layer writes only to itself.
    """

    def __init__(
        self,
        n_layers,
        d_model,
        n_features,
        cross_layer=True,
        threshold=0.03,
        bandwidth=1.0
    ):
        super().__init__()

        if threshold <= 0:
            raise ValueError("threshold must be positive.")

        if bandwidth <= 0:
            raise ValueError("bandwidth must be positive.")

        self.n_layers = n_layers
        self.d_model = d_model
        self.n_features = n_features
        self.bandwidth = bandwidth

        # Encoder weights: one set of feature directions per source layer.
        self.W_enc = nn.Parameter(
            torch.empty(n_layers, n_features, d_model)
        )

        # Initialize encoder weights uniformly in ±1/sqrt(n_features).
        enc_bound = 1.0 / math.sqrt(n_features)
        nn.init.uniform_(self.W_enc, -enc_bound, enc_bound)

        # Decoder weights indexed by [source layer, output layer].
        self.W_dec = nn.Parameter(
            torch.empty(n_layers, n_layers, n_features, d_model)
        )

        # Initialize decoder weights uniformly in
        # ±1/sqrt(n_layers * d_model).
        dec_bound = 1.0 / math.sqrt(n_layers * d_model)
        nn.init.uniform_(self.W_dec, -dec_bound, dec_bound)

        # Store logarithms of the feature thresholds.
        self.log_threshold = nn.Parameter(
            torch.full(
                (n_layers, n_features),
                math.log(threshold)
            )
        )

        # Construct the decoder connectivity mask.
        # Cross-layer mode allows writes to the current and later layers.
        if cross_layer:
            dec_mask = torch.triu(torch.ones(n_layers, n_layers))
        else:
            # Per-layer mode allows writes only to the same layer.
            dec_mask = torch.eye(n_layers)

        self.register_buffer("dec_mask", dec_mask)

        # Input and output normalization scales.
        # These are buffers rather than trainable parameters.
        self.register_buffer("in_scale", torch.ones(n_layers))
        self.register_buffer("out_scale", torch.ones(n_layers))

    def decoder(self):
        """
        Return decoder weights with the connectivity mask applied.

        Returns:
            Tensor of shape (n_layers, n_layers, n_features, d_model).
        """
        mask = self.dec_mask[:, :, None, None]
        return self.W_dec * mask

    def enc_vectors(self):
        """
        Return encoder vectors expressed in the model's original units.

        Input scales normalize the residual stream before encoding.
        """
        return self.W_enc / self.in_scale[:, None, None]

    def dec_vectors(self):
        """
        Return decoder vectors expressed in the model's original units.

        Each output layer's decoder vectors are multiplied by its
        corresponding output scale.
        """
        return self.decoder() * self.out_scale[None, :, None, None]

    def preactivation(self, l, x):
        """
        Compute feature preactivations for layer l.

        Args:
            l: Source layer index.
            x: Residual stream of shape (..., d_model).

        Returns:
            Feature preactivations of shape (..., n_features).
        """
        return x @ self.enc_vectors()[l].T

    def encode_layer(self, l, x):
        """
        Encode the residual stream of layer l using JumpReLU.

        Each feature has its own learnable threshold.
        """
        z = self.preactivation(l, x)
        threshold = self.log_threshold[l].exp()

        return jumprelu(
            z,
            threshold,
            bandwidth=self.bandwidth
        )

    def decode_layer(self, l, acts):
        """
        Decode contributions from all source layers up to layer l.

        Only features from source layers s <= l contribute to the
        reconstruction of output layer l.

        Args:
            l: Target output layer index.
            acts: Feature activations with shape
                  (n_layers, ..., n_features).

        Returns:
            Reconstructed MLP output of shape (..., d_model).
        """
        dec = self.dec_vectors()

        # Accumulate contributions only from source layers <= l.
        output = None

        for s in range(l + 1):
            contribution = acts[s] @ dec[s, l]

            if output is None:
                output = contribution
            else:
                output = output + contribution

        return output

    def encode(self, xs):
        """
        Encode residual streams from all Transformer layers.

        Args:
            xs: Tensor of shape (n_layers, ..., d_model).

        Returns:
            Feature activations of shape
            (n_layers, ..., n_features).
        """
        return torch.stack(
            [
                self.encode_layer(l, xs[l])
                for l in range(self.n_layers)
            ],
            dim=0
        )

    def decode(self, acts):
        """
        Decode feature activations into reconstructed MLP outputs.

        Args:
            acts: Tensor of shape (n_layers, ..., n_features).

        Returns:
            Reconstructed outputs of shape
            (n_layers, ..., d_model).
        """
        return torch.stack(
            [
                self.decode_layer(l, acts)
                for l in range(self.n_layers)
            ],
            dim=0
        )

    def forward(self, xs):
        """
        Encode all layer activations and reconstruct their MLP outputs.
        """
        return self.decode(self.encode(xs))

# Step 4 - clt_loss
def clt_loss(clt, xs, ys, lam, c):
    """
    Compute the reconstruction and sparsity losses for a Cross-Layer
    Transcoder.

    Args:
        clt: CrossLayerTranscoder instance.
        xs (torch.Tensor): Residual streams with shape
            (n_layers, n, d_model).
        ys (torch.Tensor): Target MLP outputs with shape
            (n_layers, n, d_model).
        lam (float): Sparsity regularization coefficient (lambda).
        c (float): Scaling coefficient for the tanh sparsity penalty.

    Returns:
        tuple:
            mse (torch.Tensor): Reconstruction loss, returned as a
                single-element tensor.
            sparsity (torch.Tensor): Weighted tanh sparsity penalty.
    """
    # Encode the residual streams into sparse feature activations.
    acts = clt.encode(xs)

    # Decode the feature activations to reconstruct the MLP outputs.
    y_hat = clt.decode(acts)

    # Get the masked decoder weights in normalized units.
    decoder = clt.decoder()

    # ---------------------------------------------------------
    # 1. Reconstruction loss
    # ---------------------------------------------------------

    # Normalize reconstruction errors by the output scale of each layer.
    normalized_error = (
        y_hat - ys
    ) / clt.out_scale[:, None, None]

    # Sum squared errors over model dimensions, average over
    # token positions, and sum across layers.
    mse = (
        normalized_error.square()
        .sum(dim=-1)
        .mean(dim=-1)
        .sum()
    )

    # Keep the reconstruction loss as a single-element tensor.
    mse = mse.reshape(1)

    # ---------------------------------------------------------
    # 2. Tanh sparsity penalty
    # ---------------------------------------------------------

    # Compute the norm of each feature's concatenated decoder vectors.
    # decoder has shape (n_layers, n_layers, n_features, d_model).
    # Sum over output layers and model dimensions.
    decoder_norms = decoder.square().sum(dim=(1, 3)).sqrt()

    # Multiply each feature activation by its corresponding
    # concatenated decoder-vector norm.
    weighted_acts = acts * decoder_norms[:, None, :]

    # Apply the tanh sparsity penalty.
    # Sum over features, average over token positions,
    # and sum across source layers.
    sparsity_penalty = (
        torch.tanh(c * weighted_acts)
        .sum(dim=-1)
        .mean(dim=-1)
        .sum()
    )

    # Apply the sparsity regularization coefficient.
    sparsity = lam * sparsity_penalty

    return mse, sparsity

# Step 5 - train_clt
def train_clt(
    clt,
    xs,
    ys,
    steps,
    lam,
    c=1.0,
    lr=1e-3,
    batch_size=256,
    seed=0
):
    """
    Train a Cross-Layer Transcoder using reconstruction and sparsity losses.

    The input and output normalization scales are estimated from the
    recorded activations. The sparsity coefficient increases linearly
    from zero to lam throughout training.

    Args:
        clt: CrossLayerTranscoder instance.
        xs (torch.Tensor): Recorded residual streams with shape
            (n_layers, n, d_model).
        ys (torch.Tensor): Target MLP outputs with shape
            (n_layers, n, d_model).
        steps (int): Number of optimization steps.
        lam (float): Maximum sparsity regularization coefficient.
        c (float): Scaling coefficient for the tanh sparsity penalty.
        lr (float): Adam learning rate.
        batch_size (int): Number of token positions sampled per step.
        seed (int): Random seed for reproducible batch sampling.

    Returns:
        list: Training history containing one dictionary per step.
              Each dictionary stores step, lam, mse, and sparsity.
    """

    # ---------------------------------------------------------
    # 1. Initialize normalization scales from recorded data.
    # ---------------------------------------------------------
    with torch.no_grad():

        # RMS of the residual stream for each layer.
        in_scale = xs.square().mean(dim=(1, 2)).sqrt()

        # RMS of the MLP outputs for each layer.
        out_scale = ys.square().mean(dim=(1, 2)).sqrt()

        # Store the scales in the existing registered buffers.
        clt.in_scale.copy_(in_scale)
        clt.out_scale.copy_(out_scale)

    # ---------------------------------------------------------
    # 2. Initialize the random generator and Adam optimizer.
    # ---------------------------------------------------------

    # Dedicated generator ensures reproducible batch sampling.
    g = torch.Generator().manual_seed(seed)

    # Adam optimizer over all trainable transcoder parameters.
    optimizer = torch.optim.Adam(clt.parameters(), lr=lr)

    # Number of available token positions.
    n = xs.shape[1]

    # Store training metrics for every optimization step.
    history = []

    # ---------------------------------------------------------
    # 3. Training loop.
    # ---------------------------------------------------------
    for step in range(steps):

        # Linearly increase the sparsity coefficient from zero
        # to lam over the complete training run.
        lam_t = lam * step / max(1, steps - 1)

        # Randomly sample token positions.
        # The same positions are used for every Transformer layer.
        idx = torch.randperm(n, generator=g)[:batch_size]

        # Select the corresponding residual streams and MLP outputs.
        xs_batch = xs[:, idx]
        ys_batch = ys[:, idx]

        # Reset gradients from the previous optimization step.
        optimizer.zero_grad()

        # Calculate reconstruction and sparsity losses.
        mse, sparsity = clt_loss(
            clt,
            xs_batch,
            ys_batch,
            lam_t,
            c
        )

        # Combine both losses into the training objective.
        loss = mse.sum() + sparsity

        # Backpropagate through the transcoder.
        loss.backward()

        # Update trainable parameters using Adam.
        optimizer.step()

        # Record the metrics for this optimization step.
        history.append({
            "step": step,
            "lam": lam_t,
            "mse": float(mse.detach()),
            "sparsity": float(sparsity.detach())
        })

    # ---------------------------------------------------------
    # 4. Return the complete training history.
    # ---------------------------------------------------------
    return history

# Step 6 - replacement_forward
def replacement_forward(model, clt, tokens):
    """
    Run the Transformer replacement model using the Cross-Layer
    Transcoder in place of the original MLPs.

    Attention patterns and normalization denominators are recomputed
    from the replacement model's own residual stream.

    Args:
        model: The original Transformer model.
        clt: Trained CrossLayerTranscoder instance.
        tokens (torch.Tensor): Input token IDs of shape (B, T).

    Returns:
        torch.Tensor: Replacement-model logits of shape
            (B, T, n_vocab).
    """
    with torch.no_grad():

        # Initialize the residual stream using token and position embeddings.
        x = model.embed(tokens)

        # Store the transcoder feature activations for every source layer.
        # Shape: (n_layers, B, T, n_features).
        acts = x.new_zeros(
            model.n_layers,
            *x.shape[:-1],
            clt.n_features
        )

        # Execute the replacement Transformer layer by layer.
        for l in range(model.n_layers):

            # Normalize the current residual stream before attention.
            n = center(x) / norm_denominator(x)

            # Compute the attention pattern using the replacement stream.
            pattern = model.attention_pattern(l, n)

            # Apply the attention output and update the residual stream.
            attn_out = model.attention_output(l, n, pattern)
            x = x + attn_out

            # Compute the current layer's transcoder feature activations
            # from the residual stream after attention.
            acts[l] = clt.encode_layer(l, x)

            # Reconstruct the MLP output using the current layer's
            # features and all previously computed layer features.
            mlp_reconstruction = clt.decode_layer(l, acts)

            # Replace the original MLP output with the reconstruction.
            x = x + mlp_reconstruction

        # Apply the final normalization.
        final_norm = center(x) / norm_denominator(x)

        # Convert the final normalized residual stream into logits.
        logits = model.unembed(final_norm)

    return logits

# Step 7 - local_replacement
def local_replacement(model, clt, tokens, factors=None):
    """
    Construct the local replacement model for a single prompt.

    Attention patterns and normalization denominators are frozen
    using the original model's forward pass. Error terms compensate
    for imperfect transcoder reconstructions, allowing the local
    replacement model to reproduce the original model exactly.

    Optional multiplicative factors can be applied to individual
    feature activations for intervention experiments.

    Args:
        model: Original Transformer model.
        clt: Trained CrossLayerTranscoder instance.
        tokens (torch.Tensor): One-dimensional tensor of token IDs
            with shape (T,).
        factors (dict, optional): Mapping of
            (layer, position, feature_index) to multiplication factor.

    Returns:
        dict: Contains:
            - cache: Original forward-pass cache, unchanged.
            - acts: Feature activations, shape (n_layers, T, n_features).
            - preacts: Feature preactivations, shape
                (n_layers, T, n_features).
            - errors: Error terms, shape (n_layers, T, d_model).
            - logits: Local replacement model logits,
                shape (T, n_vocab).
    """

    with torch.no_grad():

        # ---------------------------------------------------------
        # 1. Record the original model's forward pass.
        # ---------------------------------------------------------

        # Add a batch dimension because run_with_cache expects
        # tokens of shape (B, T).
        cache = run_with_cache(model, tokens[None])

        # Use an empty dictionary when no feature interventions
        # have been specified.
        factors = factors or {}

        # Extract model dimensions.
        n_layers = model.n_layers
        seq_len = tokens.shape[0]

        # ---------------------------------------------------------
        # 2. Compute transcoder activations and error terms.
        # ---------------------------------------------------------

        # Stack the original residual streams at the MLP read points.
        # Shape: (n_layers, 1, T, d_model).
        resid_mid = torch.stack(cache["resid_mid"])

        # Encode the original residual streams.
        # Shape: (n_layers, 1, T, n_features).
        base = clt.encode(resid_mid)

        # Calculate the reconstruction errors:
        # error = true MLP output - transcoder reconstruction.
        # Shape: (n_layers, 1, T, d_model).
        errors = (
            torch.stack(cache["mlp_out"]) - clt.decode(base)
        )

        # Remove the batch dimension from the error terms.
        # Shape: (n_layers, T, d_model).
        errors = errors[:, 0]

        # ---------------------------------------------------------
        # 3. Initialize local replacement activations.
        # ---------------------------------------------------------

        # Start the local replacement model from the original
        # model's embedding stream, retaining the batch dimension.
        x = cache["embed"]

        # Allocate storage for feature activations and preactivations.
        # Their batch dimension is removed in the returned dictionary.
        acts = x.new_zeros(
            n_layers, seq_len, clt.n_features
        )

        preacts = torch.empty_like(acts)

        # ---------------------------------------------------------
        # 4. Execute the local replacement forward pass.
        # ---------------------------------------------------------

        for l in range(n_layers):

            # Normalize using the ORIGINAL attention denominator.
            n = center(x) / cache["attn_denom"][l]

            # Apply attention using the ORIGINAL frozen attention pattern.
            attn_out = model.attention_output(
                l,
                n,
                cache["pattern"][l]
            )

            # Update the residual stream after attention.
            x = x + attn_out

            # Record the feature preactivations at the MLP read point.
            preacts[l] = clt.preactivation(l, x)[0]

            # Compute the JumpReLU feature activations.
            # Shape: (1, T, n_features).
            layer_acts = clt.encode_layer(l, x)

            # Store activations without the batch dimension.
            acts[l] = layer_acts[0]

            # -----------------------------------------------------
            # 5. Apply optional feature interventions.
            # -----------------------------------------------------

            # Each factor is applied after feature computation
            # and before decoding, as required.
            for (layer, pos, idx), factor in factors.items():

                if layer == l:
                    acts[l, pos, idx] = (
                        acts[l, pos, idx] * factor
                    )

            # -----------------------------------------------------
            # 6. Add transcoder reconstruction and error nodes.
            # -----------------------------------------------------

            # Decode contributions from the current and all earlier
            # feature layers.
            reconstructed_mlp = clt.decode_layer(l, acts)

            # Add both the reconstructed MLP output and its error term.
            # This recovers the original MLP output when factors are
            # not supplied.
            x = (
                x
                + reconstructed_mlp.unsqueeze(0)
                + errors[l].unsqueeze(0)
            )

        # ---------------------------------------------------------
        # 7. Compute logits using the ORIGINAL final denominator.
        # ---------------------------------------------------------

        final_norm = center(x) / cache["final_denom"]

        logits = model.unembed(final_norm)

        # Remove the batch dimension from the logits.
        logits = logits[0]

    # Return the original cache unchanged and all local
    # replacement model computations.
    return {
        "cache": cache,
        "acts": acts,
        "preacts": preacts,
        "errors": errors,
        "logits": logits
    }

# Step 8 - frozen_gradients
def frozen_gradients(model, cache, layer, pos, vector):
    """
    Compute gradients of a target node with respect to the input
    embeddings and every layer's MLP output.

    The frozen forward pass uses the original attention patterns
    and normalization denominators stored in the cache.

    Args:
        model: Original Transformer model.
        cache (dict): Forward-pass cache for a batch of one prompt.
        layer (int): Target layer. Values from 0 to n_layers are valid.
                     n_layers represents the final residual stream.
        pos (int): Target token position.
        vector (torch.Tensor): Target direction of shape (d_model,).

    Returns:
        tuple:
            g_emb: Gradients with respect to embeddings,
                   shape (T, d_model).
            g_mlp: Gradients with respect to all MLP outputs,
                   shape (n_layers, T, d_model).
    """

    n_layers = model.n_layers

    # Extract the original embedding and MLP output tensors.
    # Clone them so that the original cache remains unchanged.
    embeddings = (
        cache["embed"][0]
        .detach()
        .clone()
        .requires_grad_(True)
    )

    mlp_outputs = (
        torch.stack(cache["mlp_out"])[:, 0]
        .detach()
        .clone()
        .requires_grad_(True)
    )

    # Validate the target layer and token position.
    seq_len = embeddings.shape[0]

    if not 0 <= layer <= n_layers:
        raise ValueError(
            f"layer must be between 0 and {n_layers}."
        )

    if not 0 <= pos < seq_len:
        raise ValueError(
            f"pos must be between 0 and {seq_len - 1}."
        )

    if vector.shape != (model.d_model,):
        raise ValueError(
            f"vector must have shape ({model.d_model},)."
        )

    with torch.enable_grad():

        # Start from the free input embeddings.
        # Retain the batch dimension for Transformer operations.
        x = embeddings.unsqueeze(0)

        target_stream = None

        # -----------------------------------------------------
        # Frozen forward pass.
        # -----------------------------------------------------

        for l in range(n_layers):

            # Normalize using the original frozen denominator.
            n = (
                center(x)
                / cache["attn_denom"][l].detach()
            )

            # Apply attention using the original frozen pattern.
            attn_out = model.attention_output(
                l,
                n,
                cache["pattern"][l].detach()
            )

            # Update the residual stream after attention.
            x = x + attn_out

            # Capture the target stream at the MLP read point.
            # This occurs BEFORE adding the current layer's MLP output.
            if l == layer:
                target_stream = x

            # Add the corresponding MLP output as a free input.
            x = x + mlp_outputs[l].unsqueeze(0)

        # If layer == n_layers, the target is the final residual
        # stream after every MLP output has been added.
        if layer == n_layers:
            target_stream = x

        # -----------------------------------------------------
        # Construct the scalar attribution target.
        # -----------------------------------------------------

        # Target: vector dot residual stream at the selected position.
        target = torch.sum(
            target_stream[0, pos] * vector
        )

        # -----------------------------------------------------
        # Backward pass.
        # -----------------------------------------------------

        # Calculate gradients with respect to embeddings and
        # all MLP outputs in a single autograd operation.
        g_emb, g_mlp = torch.autograd.grad(
            outputs=target,
            inputs=(embeddings, mlp_outputs),
            allow_unused=True
        )

        # When no MLP output contributes to the selected target,
        # return an appropriately shaped zero tensor.
        if g_mlp is None:
            g_mlp = torch.zeros_like(mlp_outputs)

        # Likewise, handle an unused embedding input defensively.
        if g_emb is None:
            g_emb = torch.zeros_like(embeddings)

    return g_emb, g_mlp

# Step 9 - attribution_graph
def attribution_graph(model, clt, tokens, mass=0.95, max_logits=10):
    """
    Build the attribution graph for a single input prompt.

    The graph contains embedding nodes, active transcoder feature nodes,
    error nodes, and selected output-token nodes.

    Edge weights are computed using frozen gradients and virtual
    decoder weights.

    Args:
        model: Original Transformer model.
        clt: CrossLayerTranscoder instance.
        tokens (torch.Tensor): One-dimensional input token tensor (T,).
        mass (float): Cumulative output probability threshold used
            to select output-token nodes.
        max_logits (int): Maximum number of output-token nodes.

    Returns:
        dict containing:
            nodes: Ordered list of graph nodes.
            A: Attribution matrix of shape (n_nodes, n_nodes),
               indexed as A[target, source].
            logit_weights: Probability associated with each logit node,
               and zero for every other node.
            local: Local replacement model results.
    """

    # ---------------------------------------------------------
    # 1. Construct the local replacement model.
    # ---------------------------------------------------------

    local = local_replacement(model, clt, tokens)

    # Retrieve the original forward-pass cache.
    cache = local["cache"]

    n_layers = model.n_layers
    seq_len = tokens.shape[0]

    # ---------------------------------------------------------
    # 2. Identify output-token nodes.
    # ---------------------------------------------------------

    # Calculate probabilities at the final token position.
    probs = torch.softmax(local["logits"][-1], dim=-1)

    # Sort tokens from most probable to least probable.
    sorted_tokens = torch.argsort(probs, descending=True)

    # Limit the number of candidate output tokens.
    top_k = min(max_logits, probs.numel())

    if top_k < 1:
        raise ValueError("max_logits must be at least 1.")

    top_tokens = sorted_tokens[:top_k]
    top_probs = probs[top_tokens]

    # Find the smallest number of top tokens whose cumulative
    # probability is strictly greater than the requested mass.
    cumulative_probs = top_probs.cumsum(dim=0)

    crossings = torch.nonzero(
        cumulative_probs > mass,
        as_tuple=False
    )

    if crossings.numel() > 0:
        n_logits = int(crossings[0, 0].item()) + 1
    else:
        # If the probability threshold cannot be reached within
        # max_logits, retain all available candidate tokens.
        n_logits = top_k

    selected_tokens = top_tokens[:n_logits]

    # ---------------------------------------------------------
    # 3. Construct graph nodes in the required order.
    # ---------------------------------------------------------

    nodes = []

    # (a) Embedding nodes: one node for every input position.
    for c in range(seq_len):
        nodes.append(("emb", c))

    # (b) Active feature nodes, ordered by layer, position, index.
    active_features = torch.nonzero(
        local["acts"] > 0,
        as_tuple=False
    ).tolist()

    for l, c, i in active_features:
        nodes.append(("feature", l, c, i))

    # (c) Error nodes for every layer and token position.
    for l in range(n_layers):
        for c in range(seq_len):
            nodes.append(("error", l, c))

    # (d) Output-token nodes, ordered by descending probability.
    for token in selected_tokens.tolist():
        nodes.append(("logit", int(token)))

    # Create a mapping from node tuples to their matrix indices.
    node_to_idx = {
        node: idx
        for idx, node in enumerate(nodes)
    }

    n_nodes = len(nodes)

    # ---------------------------------------------------------
    # 4. Initialize the attribution matrix and logit weights.
    # ---------------------------------------------------------

    A = local["acts"].new_zeros(
        (n_nodes, n_nodes)
    )

    logit_weights = local["acts"].new_zeros(n_nodes)

    # Store probabilities only for output-token nodes.
    for token in selected_tokens.tolist():
        token = int(token)
        idx = node_to_idx[("logit", token)]
        logit_weights[idx] = probs[token]

    # ---------------------------------------------------------
    # 5. Prepare decoder vectors in the model's original units.
    # ---------------------------------------------------------

    # Shape: (n_layers, n_layers, n_features, d_model).
    # First layer index: source layer.
    # Second layer index: output layer.
    decoder_vectors = clt.dec_vectors().detach()

    # ---------------------------------------------------------
    # 6. Compute edges into every feature and logit target.
    # ---------------------------------------------------------

    # Only feature and logit nodes are targets.
    target_nodes = [
        node for node in nodes
        if node[0] in ("feature", "logit")
    ]

    for target_node in target_nodes:

        # -----------------------------------------------------
        # Determine the target's layer, position and direction.
        # -----------------------------------------------------

        if target_node[0] == "feature":

            _, layer, pos, feature_idx = target_node

            # A feature target reads the residual stream along
            # its encoder direction in the model's own units.
            v_in = clt.enc_vectors()[
                layer, feature_idx
            ].detach()

        else:

            _, token = target_node

            # A logit target reads the final residual stream.
            layer = n_layers
            pos = seq_len - 1

            # Center the unembedding direction relative to the
            # mean logit direction and freeze final normalization.
            W_U = model.unembed.weight.detach()

            v_in = center(
                (
                    W_U[token] - W_U.mean(dim=0)
                ) / cache["final_denom"][0, -1]
            ).detach()

        # -----------------------------------------------------
        # Compute gradients into the target node.
        # -----------------------------------------------------

        g_emb, g_mlp = frozen_gradients(
            model,
            cache,
            layer,
            pos,
            v_in
        )

        # -----------------------------------------------------
        # 7. Edges from embedding nodes.
        # -----------------------------------------------------

        # Contribution of each embedding position:
        # E[c] dot d(target)/dE[c].
        emb_contributions = (
            cache["embed"][0] * g_emb
        ).sum(dim=-1)

        for c in range(seq_len):

            source_idx = node_to_idx[("emb", c)]

            A[
                node_to_idx[target_node],
                source_idx
            ] = emb_contributions[c]

        # -----------------------------------------------------
        # 8. Edges from error nodes.
        # -----------------------------------------------------

        # Each error node contributes its residual error multiplied
        # by the corresponding frozen MLP-output gradient.
        error_contributions = (
            local["errors"] * g_mlp
        ).sum(dim=-1)

        for l in range(n_layers):
            for c in range(seq_len):

                source_idx = node_to_idx[("error", l, c)]

                A[
                    node_to_idx[target_node],
                    source_idx
                ] = error_contributions[l, c]

        # -----------------------------------------------------
        # 9. Edges from active feature nodes.
        # -----------------------------------------------------

        target_idx = node_to_idx[target_node]

        for source_node in nodes:

            if source_node[0] != "feature":
                continue

            _, source_layer, source_pos, source_feature = source_node

            # Activation of the source feature.
            activation = local["acts"][
                source_layer,
                source_pos,
                source_feature
            ]

            # Virtual contribution of this source feature to
            # every MLP output layer at its token position.
            #
            # Sum over all output layers:
            # decoder[source_layer, output_layer, feature]
            # dot g_mlp[output_layer, source_position].
            virtual_weight = (
                decoder_vectors[
                    source_layer, :, source_feature, :
                ]
                * g_mlp[:, source_pos, :]
            ).sum()

            # Edge weight = source activation * virtual weight.
            edge_weight = activation * virtual_weight

            source_idx = node_to_idx[source_node]

            A[target_idx, source_idx] = edge_weight

    # ---------------------------------------------------------
    # 10. Return the complete attribution graph.
    # ---------------------------------------------------------

    return {
        "nodes": nodes,
        "A": A,
        "logit_weights": logit_weights,
        "local": local
    }

# Step 10 - logit_influence
def logit_influence(A, logit_weights):
    """
    Calculate the probability-weighted influence of every graph node
    on the output tokens, accounting for both direct and indirect paths.

    Args:
        A (torch.Tensor): Edge matrix of shape (n, n), where
            A[target, source] represents the edge weight.
        logit_weights (torch.Tensor): Tensor of shape (n,), containing
            output-token probabilities for logit nodes and zero for
            all other nodes.

    Returns:
        torch.Tensor: Influence scores of shape (n,).
    """

    # Validate input dimensions.
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square matrix.")

    n = A.shape[0]

    if logit_weights.shape != (n,):
        raise ValueError(
            "logit_weights must have shape (n_nodes,)."
        )

    # Ensure that the adjacency matrix uses a floating-point dtype.
    if not A.is_floating_point():
        A = A.to(torch.get_default_dtype())

    # Move the logit weights to the same device and dtype.
    logit_weights = logit_weights.to(
        device=A.device,
        dtype=A.dtype
    )

    # ---------------------------------------------------------
    # 1. Take absolute edge weights and normalize each target row.
    # ---------------------------------------------------------

    # Ignore the signs of edge weights.
    A_abs = A.abs()

    # Calculate the total incoming edge weight for each node.
    row_sums = A_abs.sum(dim=1, keepdim=True)

    # Normalize incoming edges so that every nonempty row sums to 1.
    # Clamp denominators to avoid division by zero.
    A_norm = A_abs / row_sums.clamp_min(1e-8)

    # ---------------------------------------------------------
    # 2. Compute indirect influence through all graph paths.
    # ---------------------------------------------------------

    # Identity matrix with the same shape, device, and dtype.
    I = torch.eye(n, device=A.device, dtype=A.dtype)

    # B = (I - A_norm)^(-1) - I
    #
    # This captures all paths of length one or greater:
    # B = A_norm + A_norm^2 + A_norm^3 + ...
    B = torch.linalg.inv(I - A_norm) - I

    # ---------------------------------------------------------
    # 3. Calculate probability-weighted node influence.
    # ---------------------------------------------------------

    # score[j] = sum_t logit_weights[t] * B[t, j]
    scores = logit_weights @ B

    return scores

# Step 11 - prune_graph
def prune_graph(
    A,
    logit_weights,
    prunable,
    node_threshold=0.8,
    edge_threshold=0.98
):
    """
    Prune an attribution graph using two cumulative-influence thresholds.

    Stage 1: Prune eligible nodes according to their cumulative
    indirect influence on output tokens.

    Stage 2: Prune edges in the remaining graph according to their
    normalized edge contributions and target-node influence.

    Args:
        A (torch.Tensor):
            Edge matrix of shape (n, n), where A[target, source]
            represents the attribution edge weight.

        logit_weights (torch.Tensor):
            Output-token probabilities of shape (n,).
            Non-output nodes have weight zero.

        prunable (torch.Tensor):
            Boolean tensor of shape (n,). True indicates that a node
            is eligible for pruning. Embedding, error, and output
            nodes should have False values.

        node_threshold (float):
            Maximum cumulative influence share for retaining nodes.

        edge_threshold (float):
            Minimum cumulative edge-score share used to determine
            the edge pruning cutoff.

    Returns:
        tuple:
            keep (torch.Tensor):
                Boolean tensor of shape (n,), indicating retained nodes.

            edge_mask (torch.Tensor):
                Boolean tensor of shape (n, n), indicating retained edges.
    """

    # ---------------------------------------------------------
    # Validate inputs.
    # ---------------------------------------------------------

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square matrix.")

    n = A.shape[0]

    if logit_weights.shape != (n,):
        raise ValueError(
            "logit_weights must have shape (n,)."
        )

    if prunable.shape != (n,):
        raise ValueError(
            "prunable must have shape (n,)."
        )

    if not 0.0 <= node_threshold <= 1.0:
        raise ValueError("node_threshold must be between 0 and 1.")

    if not 0.0 <= edge_threshold <= 1.0:
        raise ValueError("edge_threshold must be between 0 and 1.")

    # Ensure all computations use compatible devices and dtypes.
    logit_weights = logit_weights.to(
        device=A.device,
        dtype=A.dtype
    )

    prunable = prunable.to(
        device=A.device,
        dtype=torch.bool
    )

    # ---------------------------------------------------------
    # Stage 1: Node pruning.
    # ---------------------------------------------------------

    # Calculate the indirect influence score of every node.
    scores = logit_influence(A, logit_weights)

    # Identify non-output nodes.
    # Output nodes have nonzero logit probabilities.
    non_output = logit_weights == 0

    non_output_indices = torch.nonzero(
        non_output,
        as_tuple=True
    )[0]

    # Begin by retaining every node that cannot be pruned.
    keep = ~prunable.clone()

    if non_output_indices.numel() > 0:

        # Sort ALL non-output nodes by influence, largest first.
        # Stable sorting preserves their original order when scores tie.
        sorted_order = torch.argsort(
            scores[non_output_indices],
            descending=True,
            stable=True
        )

        sorted_indices = non_output_indices[sorted_order]

        sorted_scores = scores[sorted_indices]

        # Compute cumulative influence share.
        total_score = sorted_scores.sum()

        cumulative_share = (
            sorted_scores.cumsum(dim=0)
            / total_score.clamp_min(1e-8)
        )

        # A node passes if its cumulative share is <= node_threshold.
        passes = cumulative_share <= node_threshold

        # A node is retained if it passes OR is not eligible for pruning.
        keep[sorted_indices] = (
            passes | (~prunable[sorted_indices])
        )

    # ---------------------------------------------------------
    # Stage 2: Construct the node-pruned graph.
    # ---------------------------------------------------------

    # Copy the original adjacency matrix.
    sub = A.clone()

    # Remove all edges connected to dropped nodes.
    sub[~keep, :] = 0
    sub[:, ~keep] = 0

    # ---------------------------------------------------------
    # Normalize absolute incoming edge weights by target row.
    # ---------------------------------------------------------

    sub_abs = sub.abs()

    row_sums = sub_abs.sum(
        dim=1,
        keepdim=True
    )

    # Normalize each nonempty row.
    normalized_edges = (
        sub_abs / row_sums.clamp_min(1e-8)
    )

    # ---------------------------------------------------------
    # Calculate node scores on the pruned graph.
    # ---------------------------------------------------------

    node_scores = logit_influence(
        sub,
        logit_weights
    )

    # Output-node scores are their actual token probabilities,
    # rather than their indirect influence scores.
    output_nodes = ~non_output

    node_scores = torch.where(
        output_nodes,
        logit_weights,
        node_scores
    )

    # ---------------------------------------------------------
    # Calculate edge scores.
    # ---------------------------------------------------------

    # Edge score = normalized edge weight * target-node score.
    #
    # Shape: (n, n), indexed as [target, source].
    edge_scores = (
        normalized_edges * node_scores[:, None]
    )

    # ---------------------------------------------------------
    # Determine the edge pruning cutoff.
    # ---------------------------------------------------------

    # Consider every edge, sorted from highest score to lowest.
    flat_scores = edge_scores.reshape(-1)

    sorted_edge_scores, _ = torch.sort(
        flat_scores,
        descending=True,
        stable=True
    )

    # Total contribution of all edges.
    total_edge_score = sorted_edge_scores.sum()

    if total_edge_score <= 0:
        # No positive edge contributions remain.
        edge_mask = torch.zeros_like(
            A,
            dtype=torch.bool
        )

    else:

        # Calculate cumulative edge-score share.
        cumulative_edge_share = (
            sorted_edge_scores.cumsum(dim=0)
            / total_edge_score
        )

        # Find the first position reaching edge_threshold.
        crossing = torch.nonzero(
            cumulative_edge_share >= edge_threshold,
            as_tuple=True
        )[0]

        if crossing.numel() > 0:
            cut = sorted_edge_scores[crossing[0]]
        else:
            # Retain every positive edge if the threshold
            # cannot be reached.
            cut = sorted_edge_scores[-1]

        # Retain edges whose score is at least the cutoff,
        # provided their score is strictly positive.
        edge_mask = (
            (edge_scores >= cut)
            & (edge_scores > 0)
        )

    return keep, edge_mask

# Step 12 - graph_scores
def graph_scores(A, logit_weights, is_emb, is_error):
    """
    Calculate the replacement and completeness scores of an
    attribution graph.

    Error nodes are treated as sources: their incoming edges are
    removed before computing node influence and evaluation scores.

    Args:
        A (torch.Tensor):
            Attribution matrix of shape (n, n), where
            A[target, source] represents an edge weight.

        logit_weights (torch.Tensor):
            Output-token probabilities of shape (n,).
            Non-output nodes have weight zero.

        is_emb (torch.Tensor):
            Boolean tensor of shape (n,), identifying embedding nodes.

        is_error (torch.Tensor):
            Boolean tensor of shape (n,), identifying error nodes.

    Returns:
        tuple:
            replacement (float): Fraction of output influence
                attributable to embedding nodes rather than error nodes.

            completeness (float): Importance-weighted fraction of
                node inputs that do not originate from error nodes.
    """

    # ---------------------------------------------------------
    # 1. Validate inputs and prepare tensors.
    # ---------------------------------------------------------

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square matrix.")

    n = A.shape[0]

    if logit_weights.shape != (n,):
        raise ValueError("logit_weights must have shape (n,).")

    if is_emb.shape != (n,) or is_error.shape != (n,):
        raise ValueError("is_emb and is_error must have shape (n,).")

    # Convert node masks to boolean tensors on the graph's device.
    is_emb = is_emb.to(device=A.device, dtype=torch.bool)
    is_error = is_error.to(device=A.device, dtype=torch.bool)

    # Match the graph's device and dtype.
    logit_weights = logit_weights.to(
        device=A.device,
        dtype=A.dtype
    )

    # ---------------------------------------------------------
    # 2. Remove incoming edges of error nodes.
    # ---------------------------------------------------------

    # Error nodes are treated as sources, so their target rows
    # must contain no incoming edges.
    sub = A.clone()
    sub[is_error, :] = 0

    # Take absolute edge weights.
    sub = sub.abs()

    # Normalize incoming edge weights independently for each target.
    row_sums = sub.sum(dim=1, keepdim=True)

    normalized_A = (
        sub / row_sums.clamp_min(1e-8)
    )

    # ---------------------------------------------------------
    # 3. Calculate node influence scores.
    # ---------------------------------------------------------

    scores = logit_influence(
        normalized_A,
        logit_weights
    )

    # ---------------------------------------------------------
    # 4. Calculate the replacement score.
    # ---------------------------------------------------------

    # Total influence reaching the output from embedding nodes.
    embedding_influence = scores[is_emb].sum()

    # Total influence reaching the output from error nodes.
    error_influence = scores[is_error].sum()

    # Replacement score: embedding influence divided by the
    # combined embedding and error influence.
    replacement_denominator = (
        embedding_influence + error_influence
    )

    replacement = (
        embedding_influence
        / replacement_denominator.clamp_min(1e-8)
    )

    # ---------------------------------------------------------
    # 5. Calculate importance weights for completeness.
    # ---------------------------------------------------------

    # Output nodes use their actual token probabilities as
    # importance weights instead of their indirect influence scores.
    is_output = logit_weights != 0

    node_importance = torch.where(
        is_output,
        logit_weights,
        scores
    )

    # ---------------------------------------------------------
    # 6. Identify nodes that have incoming edges.
    # ---------------------------------------------------------

    # Rows with a positive original incoming edge sum correspond
    # to nodes that have inputs.
    has_inputs = row_sums.squeeze(-1) > 0

    # ---------------------------------------------------------
    # 7. Calculate the fraction of inputs from error nodes.
    # ---------------------------------------------------------

    # Sum normalized incoming contributions originating from
    # error nodes for every target node.
    error_input_fraction = normalized_A[:, is_error].sum(dim=1)

    # Fraction of each node's input that comes from non-error sources.
    non_error_input_fraction = 1.0 - error_input_fraction

    # ---------------------------------------------------------
    # 8. Calculate the importance-weighted completeness score.
    # ---------------------------------------------------------

    # Restrict the calculation to nodes that actually have inputs.
    weighted_completeness = (
        node_importance[has_inputs]
        * non_error_input_fraction[has_inputs]
    ).sum()

    total_importance = node_importance[has_inputs].sum()

    completeness = (
        weighted_completeness
        / total_importance.clamp_min(1e-8)
    )

    # Return ordinary Python floats.
    return (
        float(replacement.item()),
        float(completeness.item())
    )

# Step 13 - constrained_patch
def constrained_patch(
    model,
    clt,
    tokens,
    factors,
    end_layer,
    freeze_norm=False
):
    """
    Perform constrained feature patching inside the real Transformer.

    Selected feature activations are multiplied by specified factors.
    Their effects are propagated through the transcoder's decoder,
    while MLP outputs up to end_layer are clamped to their clean
    outputs plus the intervention-induced changes.

    Attention patterns are always frozen to those from the clean pass.
    Normalization denominators can optionally be frozen as well.

    Args:
        model: Original Transformer model.
        clt: Trained CrossLayerTranscoder instance.
        tokens (torch.Tensor): One-dimensional input token tensor (T,).
        factors (dict): Mapping of (layer, position, feature_index)
            to a multiplicative intervention factor.
        end_layer (int): Last layer whose MLP output is clamped.
            Layers after this execute their original MLPs normally.
        freeze_norm (bool): Whether to use the original normalization
            denominators. Defaults to False.

    Returns:
        dict:
            logits (torch.Tensor): Final-token logits of shape (n_vocab,).
            resid_mid (torch.Tensor): Read-point residual streams
                of shape (n_layers, T, d_model).
    """

    with torch.no_grad():

        # ---------------------------------------------------------
        # 1. Record the clean forward pass.
        # ---------------------------------------------------------

        # Cache all original Transformer computations.
        cache = run_with_cache(model, tokens[None])

        # Extract model dimensions.
        n_layers = model.n_layers
        seq_len = tokens.shape[0]

        # Validate the final clamped layer.
        if not 0 <= end_layer < n_layers:
            raise ValueError(
                f"end_layer must be between 0 and {n_layers - 1}."
            )

        # Use an empty dictionary when no interventions are provided.
        factors = factors or {}

        # Stack clean residual streams at the MLP read points.
        # Shape: (n_layers, 1, T, d_model).
        clean_resid_mid = torch.stack(cache["resid_mid"])

        # Compute feature activations from the clean forward pass.
        # Shape: (n_layers, 1, T, n_features).
        acts = clt.encode(clean_resid_mid)

        # Obtain decoder vectors in the model's original units.
        # Shape: (n_layers, n_layers, n_features, d_model).
        dec_vectors = clt.dec_vectors()

        # ---------------------------------------------------------
        # 2. Initialize the patched forward pass.
        # ---------------------------------------------------------

        # Start from the original embedding stream.
        x = cache["embed"].clone()

        # Store residual streams at every MLP read point.
        resid_mid = []

        # ---------------------------------------------------------
        # 3. Run the Transformer with constrained patching.
        # ---------------------------------------------------------

        for l in range(n_layers):

            # -----------------------------------------------------
            # A. Normalize the current residual stream.
            # -----------------------------------------------------

            if freeze_norm:
                # Reuse the original attention normalization denominator.
                denom = cache["attn_denom"][l]
            else:
                # Recompute the denominator from the patched stream.
                denom = norm_denominator(x)

            n = center(x) / denom

            # -----------------------------------------------------
            # B. Apply attention with the original frozen pattern.
            # -----------------------------------------------------

            attn_out = model.attention_output(
                l,
                n,
                cache["pattern"][l]
            )

            # Update the residual stream after attention.
            x = x + attn_out

            # Record the MLP read-point residual stream.
            # Shape per layer: (T, d_model).
            resid_mid.append(x[0].clone())

            # -----------------------------------------------------
            # C. Construct the MLP output.
            # -----------------------------------------------------

            if l <= end_layer:

                # Begin with the original clean MLP output.
                # Clone it to avoid modifying the original cache.
                y = cache["mlp_out"][l].clone()

                # Add the change induced by every patched feature
                # that can write to the current output layer.
                for (s, c, i), multiplier in factors.items():

                    # Features from future source layers cannot
                    # contribute to an earlier output layer.
                    if s > l:
                        continue

                    # Validate feature and token-position indices.
                    if not 0 <= s < n_layers:
                        raise IndexError(
                            f"Invalid source layer: {s}."
                        )

                    if not 0 <= c < seq_len:
                        raise IndexError(
                            f"Invalid token position: {c}."
                        )

                    if not 0 <= i < clt.n_features:
                        raise IndexError(
                            f"Invalid feature index: {i}."
                        )

                    # Original clean feature activation.
                    activation = acts[s, 0, c, i]

                    # Change in activation caused by multiplying
                    # the feature by the specified factor.
                    delta_activation = (
                        multiplier - 1.0
                    ) * activation

                    # Decode the feature's change into the current
                    # MLP output layer.
                    delta_output = (
                        delta_activation
                        * dec_vectors[s, l, i]
                    )

                    # Apply the contribution at the feature's
                    # original token position.
                    y[0, c] = y[0, c] + delta_output

            else:

                # After end_layer, use the original MLP normally
                # on the current patched residual stream.
                y = model.mlp(l, x)

            # -----------------------------------------------------
            # D. Add the MLP output to the residual stream.
            # -----------------------------------------------------

            x = x + y

        # ---------------------------------------------------------
        # 4. Compute final logits.
        # ---------------------------------------------------------

        if freeze_norm:
            # Reuse the original final normalization denominator.
            final_denom = cache["final_denom"]
        else:
            # Recompute normalization using the final patched stream.
            final_denom = norm_denominator(x)

        final_norm = center(x) / final_denom

        # Convert the normalized residual stream into logits.
        logits = model.unembed(final_norm)

        # Return logits for the final token position.
        logits = logits[0, -1]

        # Stack all MLP read-point residual streams.
        # Shape: (n_layers, T, d_model).
        resid_mid = torch.stack(resid_mid)

    return {
        "logits": logits,
        "resid_mid": resid_mid
    }

