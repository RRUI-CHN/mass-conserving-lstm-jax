# AI-assisted development workflow

These guidelines adapt the working instructions used with GitHub Copilot in VS Code. ChatGPT also helped with implementation review, writing and preparing the public project. The [experiment log](tasks.md) records the numerical checks.

## Before editing

1. Read the [specification](spec.md), [architecture](architecture.md) and relevant notebook section.
2. Select one task and identify the output that would verify it. Keep unrelated cells and settings unchanged.
3. Explain any proposed change to the data distribution, model comparison or evaluation protocol before applying it.

## Review a change

- Trace the six input features and the volume target through the training step. Keep simulated consumption out of both.
- Check that the scaler uses only the current training subset. Verify that the balance equation receives unscaled quantities.
- Split random keys for independent operations. Keep batches aligned across the two models.
- Check the constrained output before training. If physical error is positive, inspect the sign of the loss term and the units of the flows.

## Verify and record

Run the relevant cells in the notebook kernel. If the assistant cannot execute them, identify the cells to run and wait for the observed outputs. A syntax check alone cannot establish that training works.

Record measured values, including unexpected ones. If the simulator changes, regenerate the data and repeat every dependent experiment before replacing the reported metrics. Keep short execution checks separate from full training runs.
