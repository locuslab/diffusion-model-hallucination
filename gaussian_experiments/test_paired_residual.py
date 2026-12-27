import unittest

import torch

from paired_residual import GaussianDiffusion, get_beta_schedule, residual


class PairedResidualTest(unittest.TestCase):
    def setUp(self):
        self.diffusion = GaussianDiffusion(
            betas=get_beta_schedule("linear", beta_start=.001, beta_end=.2, timesteps=100),
            model_mean_type="eps", model_var_type="fixed-large", loss_type="mse")

    def test_zero_epsilon_prediction(self):
        # With epsilon = 0 the predicted clean value is x + noise * scale.
        x = torch.tensor([[1.], [2.], [3.]])
        z = torch.tensor([[1.], [0.], [-2.]])
        scale = self.diffusion.sqrt_recip_m1_alphas_bar[4]
        scores = residual(self.diffusion, lambda xt, t: torch.zeros_like(xt), x, 4, (z, -z))
        torch.testing.assert_close(scores, z[:, 0].abs() * scale)

    def test_exact_noise_prediction(self):
        x = torch.tensor([[1.5]])
        noise = torch.ones_like(x)
        score = residual(self.diffusion, lambda xt, t: noise, x, 4, (noise,))
        torch.testing.assert_close(score, torch.zeros(1))


if __name__ == "__main__":
    unittest.main()
