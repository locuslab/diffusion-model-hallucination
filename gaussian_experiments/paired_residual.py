"""CPU ablation of low-density detection on the three-mode Gaussian1D task."""

import argparse

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from ddpm_torch.toy import Decoder, Gaussian1D, GaussianDiffusion, get_beta_schedule


@torch.inference_mode()
def residual(diffusion, model, x, step, noise):
    """RMS displacement of the clean estimates from x, one score per sample."""
    t = torch.full((len(x),), step, device=x.device, dtype=torch.long)
    errors = []
    for z in noise:
        xt = diffusion.q_sample(x, t, noise=z)
        pred = diffusion.p_mean_var(model, xt, t, clip_denoised=False, return_pred=True)[-1]
        errors.append((pred - x).square())
    return torch.stack(errors).mean(dim=0).sqrt().squeeze(-1)


def experiment(seed, updates, timesteps):
    torch.manual_seed(seed)
    means = np.array([1., 2., 3.])
    data = Gaussian1D(size=4096, means=means, random_state=seed + 1000).data
    data = torch.from_numpy(data).view(-1, 1)
    model = Decoder(1, 64, 2)
    diffusion = GaussianDiffusion(
        betas=get_beta_schedule("linear", beta_start=.001, beta_end=.2, timesteps=timesteps),
        model_mean_type="eps", model_var_type="fixed-large", loss_type="mse")
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    for _ in range(updates):
        batch = data[torch.randint(len(data), (256,))]
        t = torch.randint(timesteps, (len(batch),))
        loss = diffusion.train_losses(model, x_0=batch, t=t).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    model.eval()
    x, _, _, preds = diffusion.p_sample_save_all(model, shape=(4096, 1), seed=seed + 2000)
    low_density = np.abs(x.numpy() - means).min(axis=1) > .30
    trajectory = torch.stack(preds[-100:], dim=1).squeeze(-1).numpy()
    scores = {f"variance_{w}": trajectory[:, -w:].var(axis=1) for w in (5, 10, 15, 20, 100)}

    # The target perturbation in data space is half the known distance cutoff.
    step = int((diffusion.sqrt_recip_m1_alphas_bar - .15).abs().argmin())
    one = torch.ones_like(x)
    probes = {
        "paired": (one, -one),
        "normal": torch.randn(2, *x.shape, generator=torch.Generator().manual_seed(seed + 3000)),
        "signs": torch.randint(2, (2, *x.shape), generator=torch.Generator().manual_seed(seed + 4000))
                 .to(x.dtype).mul(2).sub(1),
        "zero": (torch.zeros_like(x),),
    }
    for name, noise in probes.items():
        scores[name] = residual(diffusion, model, x, step, noise).numpy()
    # An unstable reverse trajectory can be nonfinite on long schedules.
    # Use exactly the same examples for all scores and report exclusions.
    valid = np.isfinite(x.numpy()[:, 0])
    for score in scores.values():
        valid &= np.isfinite(score)
    return low_density, scores, valid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[301])
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--timesteps", type=int, choices=(100, 1000), default=100)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        labels, scores, valid = experiment(seed, args.updates, args.timesteps)
        if not valid.all():
            print(f"Seed {seed}, excluded {(~valid).sum()} of {len(valid)} draws across all scores")
        labels = labels[valid]
        print(f"Seed {seed}, low-density samples {labels.sum()}/{len(labels)}")
        if labels.all() or not labels.any():
            print("AUROC undefined for a single class")
            continue
        for name, score in scores.items():
            print(f"{name:>12}  AUROC {roc_auc_score(labels, score[valid]):.6f}")
