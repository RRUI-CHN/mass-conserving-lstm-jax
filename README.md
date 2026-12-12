# Mass-conserving LSTM in JAX

Can a reservoir forecast look accurate while creating water? A standard LSTM can predict more water than the reservoir holds after inflow and controlled release. In this experiment, predicting the hidden loss instead cut test MAE from **0.370 to 0.120** and eliminated implied negative consumption.

[Explore the notebook with saved outputs](notebooks/mass_balance.ipynb) · [Training curves](figures/training.png) · [Forecasts](figures/volume.png)

## What changes when data is scarce?

![Test MSE on a logarithmic scale across five training set sizes. The constrained model stays near 0.02 while the direct model improves from 318 to 5.67.](figures/low-data.png)

With just 25 training sequences, the constrained model reached **0.0255** test MSE. With 300, it reached **0.0228**. The direct model was much more sensitive to training set size.

Each point comes from a fresh run on a nested subset with the same 100 test sequences. At 300 epochs, 25 sequences give 300 optimizer updates and 300 sequences give 3,000. The gap reflects both data availability and optimization time. Each size was run once.

## What the network learns

Suppose a reservoir holds 100 units, gains 3 and releases 2. A prediction of 101.1 is impossible under the model, even if the true value is 100.9. Its squared error is only 0.04, yet it implies a loss of negative 0.1 units.

Both LSTMs use observed storage, inflow, release, temperature, hour and day of year. The direct model predicts next-hour storage. The constrained model estimates a nonnegative loss with softplus and computes storage in the original units.

$$\hat c_t = \mathrm{softplus}(W h_t + b)$$

$$\hat m_{t+1} = m_t + r_t - q_t - \hat c_t$$

Training uses only next-hour storage as the target. The simulated losses are available for the diagnostic below. The model captures the daily pattern without being trained on loss labels.

![True and inferred consumption for a held-out sequence](figures/consumption.png)

## Main experiment

| Held-out metric | Direct LSTM | Mass-conserving LSTM |
|---|---:|---:|
| MSE | 4.975310 | 0.022789 |
| MAE | 0.369561 | 0.120483 |
| Physical error | 0.170137 | 0.000000 |
| Training time on CPU | 86.393 s | 87.157 s |

Physical error measures the average amount by which predictions exceed available water across all 48,000 test hours. The constrained output guarantees zero excess even before training. The [simulator](figures/reservoir.png) has no empty-tank cutoff, so storage can still become negative.

The main run uses 300 training sequences of 480 hours each, with a separate seed from the subset study. Both models use 32 hidden units, Adam at 0.01, batches of 32 sequences, matched shuffles and 300 epochs. Training time includes JIT compilation. The direct model's loss was still falling at the final epoch.

Each forecast starts from observed storage. Performance on recursive forecasts or real reservoirs remains untested.

## How the experiment was developed

The [experiment specification](docs/spec.md) sets separate tests for forecast accuracy and conservation. One check catches a subtle mistake early. If the constrained model creates water **before its first training step**, inspect the output equation and units before tuning the optimizer.

| Document | What it covers |
|---|---|
| [Specification](docs/spec.md) | The prediction task, information available at each hour and acceptance criteria |
| [Architecture](docs/architecture.md) | How the same observations reach the LSTM and the balance equation in different units |
| [Experiment log](docs/tasks.md) | Checks, fixes and results for all five training set sizes |
| [AI-assisted workflow](docs/aiRules.md) | How changes were scoped, reviewed and verified with notebook outputs |

## Run locally

Use Python 3.13 in a fresh virtual environment. The notebook generates all data locally and runs on CPU.

```bash
git clone https://github.com/RRUI-CHN/mass-conserving-lstm-jax.git
cd mass-conserving-lstm-jax
python -m pip install -r requirements.txt
python -m jupyterlab notebooks/mass_balance.ipynb
```

Run all cells in order. Seed 42 controls the main experiment and 2026 controls the subset study. Timings depend on hardware.

Adapted from a deep learning practical at the University of Barcelona. GitHub Copilot and ChatGPT assisted with implementation, writing and project preparation.
