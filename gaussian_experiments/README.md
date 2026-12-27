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


### Optional 1D detection comparison

Run the following commands from `gaussian_experiments` to compare trajectory
variance and denoising residuals in a small CPU experiment. This uses the
three modes above, 4,096 training points, 4,096 draws per model and a smaller
decoder. It runs independently of the training and filtering scripts.

```sh
python paired_residual.py --seeds 301 --updates 1000
python -m unittest test_paired_residual
```

A draw is counted as low-density if it lies farther than 0.30 (six standard
deviations) from every mode. For each generated value x, choose the step
whose data-space noise scale is closest to 0.15, half that known cutoff.
Use forward noise of +1 and -1 at this step and ask the model for two
clean estimates p and n. The paired score is
`sqrt(((p - x)**2 + (n - x)**2) / 2)`. It measures both disagreement between
the estimates and displacement of their midpoint from x.

Higher AUROC means better ranking of low-density draws. The paired score
costs two additional denoiser evaluations per sample. The script also tests
two independent standard normal draws, two independent random signs, a
zero-noise control and variance over five trailing window sizes. All methods
use the same samples and report any nonfinite exclusions.

To repeat the comparison, use `--seeds $(seq 301 320)` with 1,000 and 5,000
updates separately. The default schedule has 100 steps. For a longer
schedule use `--timesteps 1000 --seeds $(seq 301 310)`. Average the AUROCs
across seeds. This diagnostic depends on the known toy scale and does not
measure image quality.

### Dataset Choices

- `gaussian1d`: 1D Gaussian distribution.
- `gaussian25`: 25-component Gaussian mixture in 2D.
- `gaussian25_rotated`: Rotated 25-component Gaussian mixture in 2D.

## Acknowledgements

This codebase builds upon the implementation provided in the [ddpm-torch repository](https://github.com/tqch/ddpm-torch). We are grateful to the authors for making their code publicly available.
