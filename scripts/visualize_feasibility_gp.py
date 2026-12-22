#!/usr/bin/env python3
"""Visualize the learned feasibility GP from a SMAUG optimization run.

This script loads the feasibility GP state saved during an optimization run
and plots the predicted feasibility probability across the parameter space.

Usage:
    python visualize_feasibility_gp.py <run_directory>
    python visualize_feasibility_gp.py <run_directory> --param wall_thickness
    python visualize_feasibility_gp.py <run_directory> --output feasibility.png

Example:
    python visualize_feasibility_gp.py /path/to/opt-20260914-093131-1109/
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import gpytorch
from gpytorch.likelihoods import BernoulliLikelihood
from gpytorch.models import ApproximateGP
from gpytorch.variational import CholeskyVariationalDistribution, VariationalStrategy
from gpytorch.means import ConstantMean
from gpytorch.kernels import ScaleKernel, RBFKernel


class _FeasibilityGP(ApproximateGP):
    """Reconstruction of the feasibility GP model for visualization."""

    def __init__(self, train_x: torch.Tensor, train_y: torch.Tensor) -> None:
        inducing_points = train_x.clone().double()
        variational_distribution = CholeskyVariationalDistribution(
            inducing_points.size(0)
        )
        variational_strategy = VariationalStrategy(
            self,
            inducing_points,
            variational_distribution,
            learn_inducing_locations=False,
        )
        super().__init__(variational_strategy)
        self.mean_module = ConstantMean()
        self.covar_module = ScaleKernel(RBFKernel())
        self.to(dtype=torch.double)

    def forward(self, x: torch.Tensor) -> gpytorch.distributions.MultivariateNormal:
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


def load_feasibility_gp(
    state_path: str,
) -> tuple[
    _FeasibilityGP,
    BernoulliLikelihood,
    torch.Tensor,
    torch.Tensor,
    list[str],
    list[tuple[float, float]] | None,
]:
    """Load feasibility GP state from JSON file.

    Args:
        state_path: Path to feasibility_gp.json

    Returns:
        Tuple of (model, likelihood, train_X, train_y, param_names, param_bounds)
        where param_bounds is a list of (low, high) tuples or None if not available
    """
    with open(state_path) as f:
        state = json.load(f)

    # Reconstruct training data
    train_X = torch.tensor(state["train_X"], dtype=torch.double)
    train_y = torch.tensor(state["train_y"], dtype=torch.double)

    # Reconstruct model and likelihood
    model = _FeasibilityGP(train_X, train_y)
    likelihood = BernoulliLikelihood()
    likelihood.to(dtype=torch.double)

    # Load state dicts
    # Convert all values to tensors - PyTorch expects tensors even for scalar parameters
    def to_tensor(v: object) -> object:
        if isinstance(v, list):
            return torch.tensor(v, dtype=torch.double)
        elif isinstance(v, (int, float, bool)):
            # Convert scalars to 0-dimensional tensors
            return torch.tensor(v, dtype=torch.double)
        else:
            return v

    model_state = {k: to_tensor(v) for k, v in state["model_state_dict"].items()}
    likelihood_state = {
        k: to_tensor(v) for k, v in state["likelihood_state_dict"].items()
    }

    model.load_state_dict(model_state)
    likelihood.load_state_dict(likelihood_state)

    model.eval()
    likelihood.eval()

    param_names = state["param_names"]
    # Backward compatibility: param_bounds may not exist in older files
    param_bounds = state.get("param_bounds", None)

    return model, likelihood, train_X, train_y, param_names, param_bounds


def predict_feasibility(
    model: _FeasibilityGP, likelihood: BernoulliLikelihood, X: torch.Tensor
) -> torch.Tensor:
    """Predict feasibility probability for input points."""
    model.eval()
    likelihood.eval()

    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        f_dist = model(X)
        pred_dist = likelihood(f_dist)
        prob_feasible = pred_dist.mean

    return prob_feasible


def plot_1d_feasibility(
    model: _FeasibilityGP,
    likelihood: BernoulliLikelihood,
    train_X: torch.Tensor,
    train_y: torch.Tensor,
    param_idx: int,
    param_name: str,
    param_bounds: list[tuple[float, float]] | None = None,
    output_path: str | None = None,
) -> None:
    """Plot 1D feasibility slice for a single parameter.

    Args:
        model: Fitted feasibility GP
        likelihood: Fitted Bernoulli likelihood
        train_X: Training inputs (normalized [0,1])
        train_y: Training labels
        param_idx: Index of parameter to plot
        param_name: Name of parameter
        param_bounds: Optional list of (low, high) bounds for denormalization
        output_path: Optional path to save figure
    """
    n_dims = train_X.shape[1]

    # Create grid for the parameter of interest
    x_grid = torch.linspace(0, 1, 200, dtype=torch.double)

    # For other dimensions, use median of training data
    X_test = torch.zeros((200, n_dims), dtype=torch.double)
    for i in range(n_dims):
        if i == param_idx:
            X_test[:, i] = x_grid
        else:
            X_test[:, i] = train_X[:, i].median()

    # Predict feasibility
    prob_feas = predict_feasibility(model, likelihood, X_test).numpy()

    # Denormalize for plotting if bounds are available
    if param_bounds is not None:
        low, high = param_bounds[param_idx]
        x_plot = x_grid.numpy() * (high - low) + low
        param_vals_plot = train_X[:, param_idx].numpy() * (high - low) + low
        xlabel = f"{param_name}"
    else:
        x_plot = x_grid.numpy()
        param_vals_plot = train_X[:, param_idx].numpy()
        xlabel = f"{param_name} (normalized)"

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot feasibility probability
    ax.plot(x_plot, prob_feas, "b-", linewidth=2, label="p(feasible | x)")
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5, label="Decision boundary")

    # Plot training data
    feasible_mask = train_y.numpy() == 1.0
    ax.scatter(
        param_vals_plot[feasible_mask],
        np.ones(feasible_mask.sum()) * 1.05,
        color="green",
        marker="^",
        s=100,
        alpha=0.6,
        label="Feasible trials",
    )
    ax.scatter(
        param_vals_plot[~feasible_mask],
        np.ones((~feasible_mask).sum()) * -0.05,
        color="red",
        marker="v",
        s=100,
        alpha=0.6,
        label="Infeasible trials",
    )

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel("Probability of Feasibility", fontsize=12)
    ax.set_title(
        f"Feasibility GP: {param_name}\n(other params held at median)", fontsize=14
    )
    ax.set_ylim(-0.1, 1.1)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved plot to {output_path}")
    else:
        plt.show()


def plot_2d_feasibility(
    model: _FeasibilityGP,
    likelihood: BernoulliLikelihood,
    train_X: torch.Tensor,
    train_y: torch.Tensor,
    param_idx1: int,
    param_idx2: int,
    param_names: list[str],
    param_bounds: list[tuple[float, float]] | None = None,
    output_path: str | None = None,
) -> None:
    """Plot 2D feasibility heatmap for a pair of parameters.

    Args:
        model: Fitted feasibility GP
        likelihood: Fitted Bernoulli likelihood
        train_X: Training inputs (normalized [0,1])
        train_y: Training labels
        param_idx1: Index of first parameter
        param_idx2: Index of second parameter
        param_names: List of parameter names
        param_bounds: Optional list of (low, high) bounds for denormalization
        output_path: Optional path to save figure
    """
    n_dims = train_X.shape[1]

    # Create 2D grid
    n_grid = 100
    x1_grid = torch.linspace(0, 1, n_grid, dtype=torch.double)
    x2_grid = torch.linspace(0, 1, n_grid, dtype=torch.double)
    X1, X2 = torch.meshgrid(x1_grid, x2_grid, indexing="ij")

    # Build test points
    X_test = torch.zeros((n_grid * n_grid, n_dims), dtype=torch.double)
    for i in range(n_dims):
        if i == param_idx1:
            X_test[:, i] = X1.flatten()
        elif i == param_idx2:
            X_test[:, i] = X2.flatten()
        else:
            X_test[:, i] = train_X[:, i].median()

    # Predict feasibility
    prob_feas = predict_feasibility(model, likelihood, X_test).numpy()
    prob_feas_grid = prob_feas.reshape(n_grid, n_grid)

    # Denormalize for plotting if bounds are available
    if param_bounds is not None:
        low1, high1 = param_bounds[param_idx1]
        low2, high2 = param_bounds[param_idx2]
        X1_plot = X1.numpy() * (high1 - low1) + low1
        X2_plot = X2.numpy() * (high2 - low2) + low2
        x1_vals = train_X[:, param_idx1].numpy() * (high1 - low1) + low1
        x2_vals = train_X[:, param_idx2].numpy() * (high2 - low2) + low2
        xlabel = param_names[param_idx1]
        ylabel = param_names[param_idx2]
    else:
        X1_plot = X1.numpy()
        X2_plot = X2.numpy()
        x1_vals = train_X[:, param_idx1].numpy()
        x2_vals = train_X[:, param_idx2].numpy()
        xlabel = f"{param_names[param_idx1]} (normalized)"
        ylabel = f"{param_names[param_idx2]} (normalized)"

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))

    # Heatmap
    im = ax.contourf(
        X1_plot,
        X2_plot,
        prob_feas_grid,
        levels=20,
        cmap="RdYlGn",
        vmin=0,
        vmax=1,
    )
    plt.colorbar(im, ax=ax, label="p(feasible | x)")

    # Contour line at 0.5
    ax.contour(
        X1_plot,
        X2_plot,
        prob_feas_grid,
        levels=[0.5],
        colors="black",
        linewidths=2,
        linestyles="--",
    )

    # Plot training data
    feasible_mask = train_y.numpy() == 1.0

    ax.scatter(
        x1_vals[feasible_mask],
        x2_vals[feasible_mask],
        color="green",
        marker="o",
        s=100,
        edgecolors="black",
        linewidths=1.5,
        alpha=0.8,
        label="Feasible trials",
    )
    ax.scatter(
        x1_vals[~feasible_mask],
        x2_vals[~feasible_mask],
        color="red",
        marker="X",
        s=100,
        edgecolors="black",
        linewidths=1.5,
        alpha=0.8,
        label="Infeasible trials",
    )

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(
        f"Feasibility GP: {param_names[param_idx1]} vs {param_names[param_idx2]}\n"
        f"(other params held at median)",
        fontsize=14,
    )
    ax.legend(loc="best")

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved plot to {output_path}")
    else:
        plt.show()


def plot_all_parameters(
    model: _FeasibilityGP,
    likelihood: BernoulliLikelihood,
    train_X: torch.Tensor,
    train_y: torch.Tensor,
    param_names: list[str],
    param_bounds: list[tuple[float, float]] | None = None,
    output_dir: str | None = None,
) -> None:
    """Plot 1D feasibility for all parameters.

    Args:
        model: Fitted feasibility GP
        likelihood: Fitted Bernoulli likelihood
        train_X: Training inputs (normalized [0,1])
        train_y: Training labels
        param_names: List of parameter names
        param_bounds: Optional list of (low, high) bounds for denormalization
        output_dir: Optional directory to save figures
    """
    n_dims = len(param_names)

    # Create subplot grid
    n_cols = min(3, n_dims)
    n_rows = (n_dims + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows))

    if n_dims == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for i, param_name in enumerate(param_names):
        ax = axes[i]

        # Create grid for this parameter
        x_grid = torch.linspace(0, 1, 200, dtype=torch.double)
        X_test = torch.zeros((200, n_dims), dtype=torch.double)
        for j in range(n_dims):
            if j == i:
                X_test[:, j] = x_grid
            else:
                X_test[:, j] = train_X[:, j].median()

        # Predict feasibility
        prob_feas = predict_feasibility(model, likelihood, X_test).numpy()

        # Denormalize for plotting if bounds are available
        if param_bounds is not None:
            low, high = param_bounds[i]
            x_plot = x_grid.numpy() * (high - low) + low
            param_vals_plot = train_X[:, i].numpy() * (high - low) + low
            xlabel = param_name
        else:
            x_plot = x_grid.numpy()
            param_vals_plot = train_X[:, i].numpy()
            xlabel = f"{param_name} (norm.)"

        # Plot
        ax.plot(x_plot, prob_feas, "b-", linewidth=2, label="p(feasible | x)")
        ax.axhline(
            0.5, color="gray", linestyle="--", alpha=0.5, label="Decision boundary"
        )

        # Plot training data
        feasible_mask = train_y.numpy() == 1.0
        ax.scatter(
            param_vals_plot[feasible_mask],
            np.ones(feasible_mask.sum()) * 1.05,
            color="green",
            marker="^",
            s=50,
            alpha=0.6,
            label="Feasible trials",
        )
        ax.scatter(
            param_vals_plot[~feasible_mask],
            np.ones((~feasible_mask).sum()) * -0.05,
            color="red",
            marker="v",
            s=50,
            alpha=0.6,
            label="Infeasible trials",
        )

        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("p(feasible)", fontsize=10)
        ax.set_title(param_name, fontsize=11)
        ax.set_ylim(-0.1, 1.1)
        ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for i in range(n_dims, len(axes)):
        axes[i].axis("off")

    # Add a figure-level legend
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.98),
        fontsize=10,
    )

    plt.suptitle("Feasibility GP: All Parameters", fontsize=16, y=1.02)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if output_dir:
        output_path = os.path.join(output_dir, "feasibility_all_params.png")
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved plot to {output_path}")
    else:
        plt.show()


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Visualize feasibility GP from SMAUG optimization run"
    )
    parser.add_argument("run_dir", type=str, help="Path to optimization run directory")
    parser.add_argument(
        "--param",
        type=str,
        default=None,
        help="Parameter name to plot (1D). If not specified, plots all parameters.",
    )
    parser.add_argument(
        "--param2",
        type=str,
        default=None,
        help="Second parameter name for 2D plot. Requires --param to be set.",
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Output path for figure"
    )

    args = parser.parse_args()

    # Find feasibility GP state file
    run_dir = Path(args.run_dir)
    feas_gp_path = run_dir / "feasibility_gp.json"

    if not feas_gp_path.exists():
        print(f"Error: feasibility_gp.json not found in {run_dir}")
        print(
            "Make sure the optimization run had enable_feasibility_learning: true "
            "and has completed at least one GP fitting cycle."
        )
        sys.exit(1)

    print(f"Loading feasibility GP from {feas_gp_path}")
    model, likelihood, train_X, train_y, param_names, param_bounds = load_feasibility_gp(
        str(feas_gp_path)
    )

    n_dims = len(param_names)
    n_feasible = int((train_y == 1.0).sum().item())
    n_infeasible = int((train_y == 0.0).sum().item())

    print(f"Loaded GP with {n_dims} parameters:")
    for i, name in enumerate(param_names):
        if param_bounds is not None:
            low, high = param_bounds[i]
            print(f"  [{i}] {name}: [{low}, {high}]")
        else:
            print(f"  [{i}] {name}")
    print(f"Training data: {n_feasible} feasible, {n_infeasible} infeasible")

    # Determine what to plot
    if args.param2:
        # 2D plot
        if not args.param:
            print("Error: --param must be specified when using --param2")
            sys.exit(1)

        if args.param not in param_names:
            print(f"Error: parameter '{args.param}' not found")
            print(f"Available parameters: {', '.join(param_names)}")
            sys.exit(1)

        if args.param2 not in param_names:
            print(f"Error: parameter '{args.param2}' not found")
            print(f"Available parameters: {', '.join(param_names)}")
            sys.exit(1)

        idx1 = param_names.index(args.param)
        idx2 = param_names.index(args.param2)

        print(f"Plotting 2D feasibility: {args.param} vs {args.param2}")
        plot_2d_feasibility(
            model,
            likelihood,
            train_X,
            train_y,
            idx1,
            idx2,
            param_names,
            param_bounds=param_bounds,
            output_path=args.output,
        )

    elif args.param:
        # 1D plot for specific parameter
        if args.param not in param_names:
            print(f"Error: parameter '{args.param}' not found")
            print(f"Available parameters: {', '.join(param_names)}")
            sys.exit(1)

        idx = param_names.index(args.param)
        print(f"Plotting 1D feasibility for {args.param}")
        plot_1d_feasibility(
            model,
            likelihood,
            train_X,
            train_y,
            idx,
            args.param,
            param_bounds=param_bounds,
            output_path=args.output,
        )

    else:
        # Plot all parameters
        print("Plotting all parameters")
        output_dir = (
            str(run_dir) if args.output is None else os.path.dirname(args.output)
        )
        plot_all_parameters(
            model,
            likelihood,
            train_X,
            train_y,
            param_names,
            param_bounds=param_bounds,
            output_dir=output_dir,
        )


if __name__ == "__main__":
    main()
