import unittest

import numpy as np
import torch

from trajectory_variance import stack_predictions, trajectory_variance


class TrajectoryVarianceTest(unittest.TestCase):
    def test_sampler_shapes_and_scores(self):
        rng = np.random.default_rng(0)
        for batch, steps, dim in [(1, 1, 1), (2, 32, 1), (1, 32, 2),
                                  (5, 1000, 1), (5, 1000, 2)]:
            with self.subTest(batch=batch, steps=steps, dim=dim):
                values = rng.standard_normal((steps, batch, dim)).astype(np.float32)
                predictions = list(torch.from_numpy(values))
                actual = stack_predictions(predictions)
                expected = values.transpose(1, 0, 2)
                if dim == 1:
                    expected = expected[..., 0]
                np.testing.assert_array_equal(actual, expected)
                scores = trajectory_variance(actual, 10)
                reference = values[-10:].var(axis=0).mean(axis=1)
                np.testing.assert_allclose(scores, reference, rtol=1e-6)

    def test_last_steps_and_coordinate_average(self):
        trajectory = np.array([[[100, 0], [3, 4], [7, 4]],
                               [[0, 0], [2, 2], [2, 2]]])
        np.testing.assert_array_equal(trajectory_variance(trajectory, 2), [2, 0])
        np.testing.assert_array_equal(trajectory_variance(trajectory, 1), [0, 0])
        np.testing.assert_allclose(trajectory_variance(trajectory[:, ::-1], 5),
                                   trajectory.var(axis=1).mean(axis=1))

    def test_empty_window(self):
        for window in (0, -1):
            with self.assertRaises(ValueError):
                trajectory_variance(np.ones((2, 3)), window)
        with self.assertRaises(ValueError):
            trajectory_variance(np.empty((1, 0)), 2)


if __name__ == "__main__":
    unittest.main()
