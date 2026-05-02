"""
NeuroAid — Feature Attribution & Interpretability

Provides per-feature importance scores using:
  1. Integrated Gradients (IG) — for any differentiable model
  2. SHAP-like kernel approximation — for behavioral tabular features
  3. Simple gradient × input attribution

These help clinicians understand WHICH features drive predictions.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional


class IntegratedGradients:
    """
    Integrated Gradients attribution (Sundararajan et al., 2017).

    Computes feature importance by integrating gradients along the
    path from a baseline (zero input) to the actual input.

    More reliable than vanilla gradients — handles saturation and
    satisfies axioms (sensitivity, implementation invariance).

    Usage:
        ig = IntegratedGradients(model)
        attributions = ig.attribute(input_tensor, target_class=1)
    """

    def __init__(self, model: nn.Module):
        self.model = model

    @torch.enable_grad()
    def attribute(
        self,
        inputs: torch.Tensor,
        target_class: int = 1,
        baseline: Optional[torch.Tensor] = None,
        n_steps: int = 50,
        output_key: str = "logits",
    ) -> torch.Tensor:
        """
        Compute Integrated Gradients attributions.

        Args:
            inputs: (B, D) or (1, D) input features.
            target_class: Class index for attribution.
            baseline: (B, D) baseline input (default: zeros).
            n_steps: Number of interpolation steps.
            output_key: Model output key containing logits.

        Returns:
            (B, D) attribution scores per feature.
        """
        if baseline is None:
            baseline = torch.zeros_like(inputs)

        # Ensure inputs require grad
        inputs = inputs.detach().requires_grad_(True)
        baseline = baseline.detach()

        # Generate interpolation steps
        alphas = torch.linspace(0, 1, n_steps + 1, device=inputs.device)

        # Accumulate gradients along path
        integrated_grads = torch.zeros_like(inputs)

        self.model.eval()

        for alpha in alphas:
            # Interpolated input
            interpolated = baseline + alpha * (inputs - baseline)
            interpolated = interpolated.detach().requires_grad_(True)

            # Forward pass
            output = self.model(interpolated)

            # Extract target logit
            if isinstance(output, dict):
                logits = output[output_key]
            else:
                logits = output

            if logits.dim() > 1:
                target_logit = logits[:, target_class].sum()
            else:
                target_logit = logits.sum()

            # Backward
            target_logit.backward()

            if interpolated.grad is not None:
                integrated_grads += interpolated.grad.detach()

        # Approximate integral (trapezoidal rule)
        integrated_grads = integrated_grads / (n_steps + 1)

        # Scale by input - baseline
        attributions = (inputs.detach() - baseline) * integrated_grads

        return attributions


class GradientAttribution:
    """
    Simple gradient × input attribution.

    Faster than Integrated Gradients, but less theoretically sound.
    Good for quick feature importance estimates.
    """

    def __init__(self, model: nn.Module):
        self.model = model

    @torch.enable_grad()
    def attribute(
        self,
        inputs: torch.Tensor,
        target_class: int = 1,
        output_key: str = "logits",
    ) -> torch.Tensor:
        """
        Compute gradient × input attributions.

        Args:
            inputs: (B, D) input features.
            target_class: Class index.
            output_key: Model output key containing logits.

        Returns:
            (B, D) attribution scores.
        """
        inputs = inputs.detach().requires_grad_(True)
        self.model.eval()

        output = self.model(inputs)

        if isinstance(output, dict):
            logits = output[output_key]
        else:
            logits = output

        if logits.dim() > 1:
            target_logit = logits[:, target_class].sum()
        else:
            target_logit = logits.sum()

        target_logit.backward()

        if inputs.grad is not None:
            return (inputs * inputs.grad).detach()
        return torch.zeros_like(inputs)


class FeatureImportance:
    """
    Feature importance aggregation for behavioral features.

    Combines gradient attributions with feature names for
    clinician-readable importance reports.
    """

    def __init__(
        self,
        model: nn.Module,
        feature_names: list[str],
        method: str = "integrated_gradients",
    ):
        self.model = model
        self.feature_names = feature_names

        if method == "integrated_gradients":
            self.attributor = IntegratedGradients(model)
        else:
            self.attributor = GradientAttribution(model)

    def explain(
        self,
        inputs: torch.Tensor,
        target_class: int = 1,
        top_k: int = 10,
    ) -> list[dict]:
        """
        Get top-k most important features.

        Args:
            inputs: (1, D) input features.
            target_class: Class to explain.
            top_k: Number of features to return.

        Returns:
            List of dicts: [{"feature": "jitter", "importance": 0.35, "value": 0.008}, ...]
        """
        attributions = self.attributor.attribute(inputs, target_class=target_class)
        attr_np = attributions.squeeze(0).abs().numpy()
        input_np = inputs.squeeze(0).detach().numpy()

        # Normalize
        total = attr_np.sum()
        if total > 0:
            attr_np = attr_np / total

        # Sort by importance
        indices = np.argsort(attr_np)[::-1][:top_k]

        results = []
        for idx in indices:
            name = self.feature_names[idx] if idx < len(self.feature_names) else f"feature_{idx}"
            results.append({
                "feature": name,
                "importance": float(attr_np[idx]),
                "value": float(input_np[idx]),
                "direction": "positive" if attributions.squeeze(0)[idx] > 0 else "negative",
            })

        return results
