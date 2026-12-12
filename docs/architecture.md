# Model architecture

The [notebook](../notebooks/mass_balance.ipynb) uses JAX for simulation and gradients, Flax for recurrent layers and Optax for optimization.

## Two paths for the same observations

The simulator advances storage with `jax.lax.scan`. Hidden loss combines a base rate, temperature relative to a fixed 20 °C reference, a daily profile and noise. A lower bound of zero prevents negative loss. The calendar feature is available to the network but has no direct effect on simulated consumption.

For a batch of B sequences, the model receives a standardized tensor of shape `(B, 480, 6)`. The constrained model also receives the first three features in their original units.

```text
Standardized observations
        |
        v
Forward LSTM (32 units) -> Dense(1) -> softplus -> estimated loss
                                                        |
Raw storage + inflow - release -------------------------+ subtract loss
                                                        |
                                                        v
                                                next-hour storage
```

Independent standardization gives each feature a different offset and scale. Adding those transformed values would invalidate the balance, even if training loss decreased.

## Output layers

Both networks use separate instances of `nn.RNN(nn.LSTMCell(...))`. The hidden state at each hour has 32 features. Each output head maps those features to one scalar, giving a prediction array of shape `(B, 480)`.

| Model | Learned output | Volume forecast |
|---|---|---|
| Direct | Unrestricted scalar | The scalar itself |
| Constrained | Nonnegative loss through softplus | Available water minus estimated loss |

Both minimize volume MSE. For the constrained model, subtracting the simulated balance from the predicted balance cancels the observed storage and flows. The volume error therefore equals true loss minus predicted loss. This explains how the model learns the hidden process without consuming loss labels.

## Training and evaluation

The main experiment uses seed 42. A shared permutation of complete sequences for each epoch keeps the two models' batches aligned. Each run uses Adam at 0.01 for 300 epochs with batches of 32. The final batch of 12 contributes proportionally to the epoch mean.

`jax.value_and_grad` computes the update gradients inside a JIT-compiled step. Timers start after parameter initialization has finished, include compilation and wait for parameter updates to complete.

The subset study uses seed 2026 and starts each fit from scratch. Within each training size the models share a scaler and batch order. The [experiment log](tasks.md) separates these runs from the main comparison.
