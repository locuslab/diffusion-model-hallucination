import unittest

import numpy as np
import torch

from ddpm_torch.toy import DataStreamer


class DataStreamerTest(unittest.TestCase):
    def test_seeded_streams_replay_and_advance(self):
        for name in ("gaussian1d", "gaussian8", "gaussian25",
                     "gaussian25_rotated", "swissroll"):
            with self.subTest(dataset=name):
                def stream(seed):
                    return DataStreamer(name, batch_size=16, num_batches=3,
                                        resample=True, modes=[1, 2, 3], seed=seed)

                first = stream(0)
                replay = stream(0)
                other = stream(1)
                epoch = torch.cat(list(first))
                self.assertTrue(torch.equal(epoch, torch.cat(list(replay))))
                self.assertFalse(torch.equal(epoch, torch.cat(list(other))))
                next_epoch = torch.cat(list(first))
                self.assertFalse(torch.equal(epoch, next_epoch))
                self.assertTrue(torch.equal(next_epoch, torch.cat(list(replay))))

    def test_generated_data_is_preserved(self):
        data = np.arange(12, dtype=np.float32).reshape(6, 2)
        for seed in (None, 0, 1):
            stream = DataStreamer(data, batch_size=2, num_batches=3, seed=seed)
            np.testing.assert_array_equal(torch.cat(list(stream)).numpy(), data)


if __name__ == "__main__":
    unittest.main()
