"""Variance of predicted clean samples along a reverse diffusion trajectory."""

import numpy as np


def stack_predictions(pred_x0):
    """Convert the sampler's list of (batch, dim) predictions to saved-file order."""
    trajectories = np.stack(pred_x0, axis=1)
    if trajectories.shape[-1] == 1:
        return trajectories[..., 0]
    return trajectories


def trajectory_variance(pred_x0, last_steps):
    """Score each sample using the final last_steps predictions, or all if shorter.

    Input shape is (samples, steps, ...) in sampling order (high t to low t).
    Compute the population variance over steps, then average over coordinates.
    """
    pred_x0 = np.asarray(pred_x0)
    if pred_x0.ndim < 2 or pred_x0.shape[1] == 0:
        raise ValueError("expected trajectories with a nonempty step axis")
    if last_steps < 1:
        raise ValueError("last_steps must be positive")
    variance = np.var(pred_x0[:, -last_steps:], axis=1)
    if variance.ndim == 1:
        return variance
    return variance.mean(axis=tuple(range(1, variance.ndim)))
