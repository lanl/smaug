# Feasibility GP Visualization

This script visualizes the learned feasibility GP from a SMAUG optimization run that used `enable_feasibility_learning: true`.

## What it does

The feasibility GP learns `p(feasible | x)` - the probability that a parameter configuration will succeed (vs. crash during setup or simulation). This script:

1. Loads the saved feasibility GP state from your optimization run
2. Plots the predicted feasibility probability across the parameter space
3. Shows which regions are safe vs. crash-prone

## Requirements

```bash
pip install torch gpytorch botorch matplotlib numpy
```

## Usage

### Plot all parameters (grid of 1D slices)

```bash
python scripts/visualize_feasibility_gp.py /path/to/run/opt-YYYYMMDD-HHMMSS-XXXX/
```

This creates a multi-panel plot showing feasibility probability for each parameter (holding others at median).

### Plot a single parameter (1D)

```bash
python scripts/visualize_feasibility_gp.py /path/to/run/opt-YYYYMMDD-HHMMSS-XXXX/ --param wall_thickness
```

Shows:
- Feasibility probability curve p(feasible | wall_thickness)
- Green triangles: successful trials
- Red triangles: failed/infeasible trials
- Dashed line at 0.5: decision boundary

### Plot two parameters (2D heatmap)

```bash
python scripts/visualize_feasibility_gp.py /path/to/run/opt-YYYYMMDD-HHMMSS-XXXX/ \
    --param wall_thickness --param2 other_param
```

Shows:
- 2D heatmap of feasibility probability
- Green circles: successful trials
- Red X marks: failed trials
- Black dashed contour: 0.5 decision boundary

### Save to file

```bash
python scripts/visualize_feasibility_gp.py /path/to/run/opt-YYYYMMDD-HHMMSS-XXXX/ \
    --param wall_thickness --output feasibility_wall_thickness.png
```

## Example Output

The script loads `feasibility_gp.json` from your run directory and shows:

```
Loading feasibility GP from /path/to/opt-20260914-093131-1109/feasibility_gp.json
Loaded GP with 1 parameters:
  [0] wall_thickness
Training data: 4 feasible, 1 infeasible
Plotting 1D feasibility for wall_thickness
```

## Interpretation

- **High probability (green)**: Safe region - optimizer will favor these values
- **Low probability (red)**: Crash-prone region - optimizer avoids these
- **Sharp transitions**: GP has learned a clear boundary (e.g., geometric constraint)
- **Smooth gradients**: GP is uncertain or the constraint is soft

## When the file is created

The `feasibility_gp.json` file is automatically saved:
- **Each time** the feasibility GP is fitted during optimization
- After at least 3 trials with known feasibility status
- Only if `enable_feasibility_learning: true` in your run-spec

The file is overwritten each time the GP is re-fitted with new data, so it always reflects the latest learned model.

## File format

The `feasibility_gp.json` contains:
- `model_state_dict`: GP model parameters (kernel hyperparameters, etc.)
- `likelihood_state_dict`: Bernoulli likelihood parameters
- `train_X`: Training inputs (normalized to [0,1])
- `train_y`: Training labels (0=infeasible, 1=feasible)
- `param_names`: Parameter names in order
- Statistics: n_samples, n_feasible, n_infeasible

## Troubleshooting

**Error: feasibility_gp.json not found**
- Make sure your run had `enable_feasibility_learning: true`
- Wait until at least 3 trials have completed (with at least 1 failure)
- The file is only created after the first GP fitting

**Plot shows all green or all red**
- Not enough data yet - need both feasible and infeasible trials
- Check the logs: "Only one class present - feasibility weighting not useful"

**Feasibility probability is flat/uninformative**
- The GP hasn't found a clear pattern yet (more data needed)
- The feasibility constraint might be random/noisy
- Consider if feasibility is actually correlated with your parameters
