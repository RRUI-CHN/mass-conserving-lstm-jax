# Experiment log

These notes summarize the original development checks and saved CPU results in the [notebook](../notebooks/mass_balance.ipynb). The shorter three-epoch check of the public version verified execution only. All reported metrics below come from the full experiment.

## Data and model checks

- [x] Generate 400 sequences and verify the [sample trajectory](../figures/reservoir.png). The maximum absolute balance residual was zero. Minimum consumption was zero.
- [x] Split into 300 training and 100 test sequences. The largest absolute deviation from zero mean was below `4e-7` after scaling the training inputs. The largest deviation from unit standard deviation was below `6e-8`.
- [x] Run a two-sequence batch. Hidden states had shape `(2, 480, 32)`. Each forecast and the estimated loss had shape `(2, 480)`. All values were finite. The constrained model had zero physical error at initialization.
- [x] Check three mini-batch updates per model. The losses, gradients and updated parameters were finite. Discard these parameters before full training.

## Changes made during verification

The initial simulator centered temperature on the mean over all generated sequences. This let test temperatures influence the training targets. A fixed 20 °C reference removed the dependency. The full experiment was rerun after this change.

The first subset run referred to undefined flow variables. Reading the raw channels directly from each training subset kept the flows aligned with the corresponding targets.

## Main run

| Measurement | Direct | Constrained |
|---|---:|---:|
| Training MSE at epoch 1 | 3579.086585 | 0.706391 |
| Training MSE at epoch 300 | 2.596872 | 0.022651 |
| Test MSE | 4.975310 | 0.022789 |
| Test MAE | 0.369561 | 0.120483 |
| Physical error | 0.170137 | 0.000000 |
| CPU training time (s) | 86.393 | 87.157 |

The [training curves](../figures/training.png) show the direct model was still improving at epoch 300. The [volume forecasts](../figures/volume.png) largely overlap at the scale of a full sequence. The physical error reveals violations that are hard to see in that plot. The [estimated consumption](../figures/consumption.png) follows the daily cycle, with a test minimum of about 0.362.

## Low-data runs

| Training sequences | Direct test MSE | Constrained test MSE |
|---:|---:|---:|
| 25 | 318.006775 | 0.025523 |
| 50 | 92.204620 | 0.023349 |
| 100 | 25.821199 | 0.023331 |
| 200 | 14.607383 | 0.022841 |
| 300 | 5.665697 | 0.022791 |

The [subset comparison](../figures/low-data.png) uses fresh fits with a separate random seed, which explains why the last row differs from the main run. Each size was run once. At fixed epochs, smaller subsets also receive fewer updates. An equal-update comparison across several seeds would help separate these effects.
