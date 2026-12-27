# Gaussian Experiments

This folder consists of the code to reproduce the results of 1D and 2D Gaussian experiments.

## Usage

### Training

To start training, you can use the `train_toy.py` script. Below is an example command to run an experiment on 1D Gaussian with 3 modes:

```sh
python train_toy.py --dataset gaussian1d --modes 1 2 3 --size 50000 --wandb_project_name synthetic --wandb_entity cmu-research --epochs 10000 --exp_str code_release_test --eval-intv 5000 --log_results --timesteps 1000 --generations 1
```

More examples are present in `run.sh`

### Primary Arguments

- `--dataset`: Choice of dataset (`gaussian1d`, `gaussian25`, `gaussian25_rotated`)
- `--size`: Size of the dataset (Number of Samples)
- `--epochs`: Total number of training epochs
- `--batch-size`: Batch size for training
- `--timesteps`: Number of diffusion steps (T)
- `--num_modes`: Number of modes (for 1D only)
- `--modes`: Means of the Gaussians (for 1D only)
- `--generations`: Number of generations for recursive training
- `--num_sample_images`: Number of images to sample from the diffusion model.
- `--exp_str`: Experiment string identifier
- `--wandb_project_name`: Name of the Weights & Biases project
- `--wandb_entity`: Weights & Biases entity
- `--log_results`: Log results to Weights & Biases


### Dataset Choices

- `gaussian1d`: 1D Gaussian distribution.
- `gaussian25`: 25-component Gaussian mixture in 2D.
- `gaussian25_rotated`: Rotated 25-component Gaussian mixture in 2D.

## Scoring saved trajectories

With `train_toy_filter.py --filter_type variance`, the filter keeps the samples
with the lowest variance of the predicted clean sample (see
[Section 5 of the paper](https://arxiv.org/abs/2406.09358)). To score a saved
trajectory file separately, run the following from `gaussian_experiments` and
replace the path with your checkpoint directory.

```python
import numpy as np
from trajectory_variance import trajectory_variance

pred_x0 = np.load("path/to/gen_dataset_0_predx0.npy", mmap_mode="r")
scores = trajectory_variance(pred_x0, last_steps=15)
order = np.argsort(scores)
```

The file has shape `(samples, steps)` for 1D data or `(samples, steps, 2)` for
2D data. The step axis follows sampling order, ending at timestep zero. The
score averages the temporal variance over coordinates. Set
`--start_timestep_var` to the same positive window size when filtering during
training (default 10). A window longer than the trajectory uses all steps.

## Acknowledgements

This codebase builds upon the implementation provided in the [ddpm-torch repository](https://github.com/tqch/ddpm-torch). We are grateful to the authors for making their code publicly available.
