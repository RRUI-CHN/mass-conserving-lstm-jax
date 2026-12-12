# Experiment specification

Can a model learn unmeasured water losses from storage observations alone, given the measured flows and environmental context? Compare a direct forecast with a forecast constrained by mass balance.

## Prediction task

At hour `t`, use observations up to and including that hour to predict storage at `t+1`. Every prediction starts from observed storage. Recursive forecasting is outside this experiment.

| Quantity | Role |
|---|---|
| Current volume, inflow, controlled outflow, temperature, hour and day of year | Six input features for both models |
| Next-hour volume | Only training target |
| Simulated hidden consumption | Simulator output reserved for diagnostics |

True consumption would reveal the answer directly through the balance equation. Keep it out of both the model inputs and the loss.

## What counts as a successful comparison?

- Generate 400 independent sequences of 480 hours. Verify finite values, nonnegative consumption and the balance at every step.
- Reserve 100 whole sequences for testing. Estimate scaling statistics from the training sequences only.
- Match hidden size, optimizer, learning rate, batch size, epoch count and batch order. Start each model with fresh parameters and optimizer state.
- Measure test MSE and MAE in the original target scale. Record elapsed training time with the same timing boundaries.
- Measure physical error separately. The constrained model must give zero physical error before training and on the test set. A lower MSE is an experimental outcome, never a condition for accepting a run.

Physical error is the average of `max(0, predicted_volume - (volume + inflow - outflow))` across all test hours. A model that consistently underpredicts storage could score zero. Check MAE and the forecast plot alongside this measure.

## Low-data study

Repeat the comparison with 25, 50, 100, 200 and 300 nested training sequences. Keep the test set and hyperparameters fixed. Fit a new scaler for each subset and plot both test MSEs against training size.

See the [model design](architecture.md), [recorded results](tasks.md) and [executable notebook](../notebooks/mass_balance.ipynb).
