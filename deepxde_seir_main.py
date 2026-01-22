#!/usr/bin/env python
# coding: utf-8

"""
DeepXDE Implementation for SEIR System (Log-Scale)
Adapted from Lorenz PINN prototype for SEIR inverse problem with noisy data.

Key Features:
1. Log-scale parameterization for SEIR components (E, I, R)
2. Learnable initial conditions via soft BC constraints
3. Missing component support
4. Physics-informed loss + weighted L2 data loss
5. Two-stage optimization: ADAM -> L-BFGS
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import os
import sys
import argparse

# Set DeepXDE backend to PyTorch
os.environ["DDE_BACKEND"] = "pytorch"
import deepxde as dde
import torch


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='DeepXDE SEIR PINN')
    parser.add_argument('--beta', type=float, default=0.2, help='True beta parameter')
    parser.add_argument('--gamma', type=float, default=0.08, help='True gamma parameter')
    parser.add_argument('--sigma', type=float, default=0.1, help='True sigma parameter')
    parser.add_argument('--alpha', type=float, default=0.15, help='Noise level')
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    parser.add_argument('--t_max', type=float, default=60.0, help='Maximum time for observations')
    parser.add_argument('--d_obs', type=float, default=40/60, help='Observation density')
    parser.add_argument('--lmbda', type=float, default=100.0, help='Weight for L2 data loss')
    parser.add_argument('--lmbda_t0', type=float, default=100.0, help='Weight for initial condition BC')
    parser.add_argument('--comp_obs', type=str, default='True,True,True', 
                        help='Which components are observed (E,I,R) as True,False,True')
    parser.add_argument('--layer_sizes', type=str, default='1,40,40,40,3',
                        help='Neural network layer sizes as comma-separated values')
    parser.add_argument('--adam_iters', type=int, default=60000, help='ADAM iterations')
    parser.add_argument('--lbfgs_maxiters', type=int, default=60000, help='L-BFGS max iterations')
    parser.add_argument('--decay', type=str, default='None', 
                        help='Learning rate decay: None or exponential')
    parser.add_argument('--adam_lr', type=float, default=1e-3, help='ADAM learning rate')
    parser.add_argument('--data_path', type=str, default=None, 
                        help='Path to data CSV file')
    parser.add_argument('--output_dir', type=str, default='results_deepxde_seir',
                        help='Output directory for results')
    
    return parser.parse_args()


def load_seir_data(data_path, beta, gamma, sigma, alpha, seed, t_max, d_obs, comp_obs):
    """
    Load SEIR data from CSV file.
    
    Parameters:
    -----------
    data_path : str or None
        Path to CSV file. If None, constructs path from parameters.
    beta, gamma, sigma, alpha, seed : float/int
        Model parameters for constructing default path
    t_max : float
        Maximum time to include
    d_obs : float
        Observation density (observations per unit time)
    comp_obs : list of bool
        Which components (E, I, R) are observed
        
    Returns:
    --------
    ts_obs : np.ndarray
        Observation times (N, 1)
    x_obs : np.ndarray
        Log-scale observations (N, 3) with NaN for missing components
    orig_data : pd.DataFrame
        Original data for validation
    """
    # Construct default path if not provided
    if data_path is None:
        data_path = f"../pypigp/tfpigp/data/logSEIR_beta={beta}_gamma={gamma}_sigma={sigma}_alpha={alpha}_seed={seed}.csv"
    
    # Load and filter data
    orig_data = pd.read_csv(data_path)
    obs_data = orig_data.query(f"t <= {t_max}")
    
    # Thin data based on observation density
    thin_factor = int((obs_data.index.shape[0] - 1) / (d_obs * t_max))
    obs_data = obs_data.iloc[::thin_factor]
    
    # Extract time and observations
    ts_obs = obs_data.t.values.astype(np.float64).reshape(-1, 1)
    x_obs = obs_data[["E_obs", "I_obs", "R_obs"]].to_numpy().astype(np.float64)
    
    # Apply missing components
    for i, is_obs in enumerate(comp_obs):
        if not is_obs:
            x_obs[:, i] = np.nan
    
    # Convert to log scale
    x_obs = np.log(x_obs)
    
    return ts_obs, x_obs, orig_data


def create_seir_model(t_max, ts_obs, x_obs, n_physics, lmbda, lmbda_t0, 
                      layer_sizes, activation='tanh', seed=858):
    """
    Create DeepXDE SEIR model with learnable parameters and initial conditions.
    
    Parameters:
    -----------
    t_max : float
        Maximum time domain
    ts_obs : np.ndarray
        Observation times
    x_obs : np.ndarray
        Log-scale observations (with potential NaNs)
    n_physics : int
        Number of physics collocation points
    lmbda : float
        Weight for data loss
    lmbda_t0 : float
        Weight for initial condition BC
    layer_sizes : list
        Neural network architecture
    activation : str
        Activation function
    seed : int
        Random seed
        
    Returns:
    --------
    model : dde.Model
        Compiled DeepXDE model
    trainable_vars : dict
        Dictionary of trainable variables
    bc_names : list
        Names of boundary conditions for loss tracking
    """
    # Set random seeds
    dde.config.set_random_seed(seed)
    torch.random.manual_seed(seed)
    
    # Create time domain geometry
    geom = dde.geometry.TimeDomain(0.0, t_max)
    
    # Physics collocation points
    t_physics = np.linspace(0.0, t_max, n_physics).reshape(-1, 1)
    
    # Instantiate trainable ODE parameters (log-scale)
    log_beta = dde.Variable(0.0)
    log_gamma = dde.Variable(0.0)
    log_sigma = dde.Variable(0.0)
    
    # Learnable initial conditions (log-scale)
    ic_logE = dde.Variable(initial_value=x_obs[0, 0] if ~np.isnan(x_obs[0, 0]) else 0.0)
    ic_logI = dde.Variable(initial_value=x_obs[0, 1] if ~np.isnan(x_obs[0, 1]) else 0.0)
    ic_logR = dde.Variable(initial_value=x_obs[0, 2] if ~np.isnan(x_obs[0, 2]) else 0.0)
    
    # Define SEIR ODE system (log-scale)
    def seir_ode(t, y):
        """
        SEIR ODE in log-scale.
        
        y: (N, 3) = [log_E, log_I, log_R]
        Returns: 3 physics residuals
        """
        log_E, log_I, log_R = y[:, 0:1], y[:, 1:2], y[:, 2:3]
        
        # Convert to original scale
        E = torch.exp(log_E)
        I = torch.exp(log_I)
        R = torch.exp(log_R)
        
        # Compute S (deterministic constraint: S + E + I + R = 1)
        S = 1.0 - (E + I + R)
        
        # Get parameters in original scale
        beta = torch.exp(log_beta)
        gamma = torch.exp(log_gamma)
        sigma = torch.exp(log_sigma)
        
        # Compute gradients using autograd
        dlogE_dt = dde.grad.jacobian(y, t, i=0)
        dlogI_dt = dde.grad.jacobian(y, t, i=1)
        dlogR_dt = dde.grad.jacobian(y, t, i=2)
        
        # ODE dynamics in original scale
        dE_dt = beta * S * I - sigma * E
        dI_dt = sigma * E - gamma * I
        dR_dt = gamma * I
        
        # Convert to log-scale derivatives: d(log y)/dt = (dy/dt) / y
        dlogE_dt_ode = dE_dt / E
        dlogI_dt_ode = dI_dt / I
        dlogR_dt_ode = dR_dt / R
        
        # Return residuals
        return [
            dlogE_dt - dlogE_dt_ode,
            dlogI_dt - dlogI_dt_ode,
            dlogR_dt - dlogR_dt_ode
        ]
    
    # Create boundary conditions for data and initial conditions
    bcs = []
    bc_names = []
    bc_weights = []
    
    # Handle t=0 separately with learnable ICs
    for i, var in enumerate(["E", "I", "R"]):
        if ~np.isnan(x_obs[0, i]):
            bcs.append(
                dde.icbc.PointSetBC(
                    points=np.array([[0.0]]),
                    values=x_obs[0:1, i:i+1],
                    component=i
                )
            )
            bc_names.append(f"t0_{var}")
            bc_weights.append(lmbda_t0)
    
    # Add data points (excluding t=0) as BCs
    for i, var in enumerate(["E", "I", "R"]):
        vals = x_obs[1:, i:i+1]
        obs_idxs = ~np.isnan(vals[:, 0])
        if np.any(obs_idxs):
            bcs.append(
                dde.icbc.PointSetBC(
                    points=ts_obs[1:, :][obs_idxs, :],
                    values=vals[obs_idxs, :],
                    component=i
                )
            )
            bc_names.append(f"data_{var}")
            bc_weights.append(lmbda)
    
    # Create DeepXDE PDE object
    data = dde.data.PDE(
        geometry=geom,
        pde=seir_ode,
        bcs=bcs,
        num_domain=0,
        num_boundary=0,
        anchors=t_physics
    )
    
    # Create neural network
    net = dde.nn.FNN(
        layer_sizes=layer_sizes,
        activation=activation,
        kernel_initializer="Glorot uniform"
    )
    
    # Output transform: NN2(t) = IC-learnable + t * NN1(t)
    def output_transform(t, yhat1):
        ics = torch.stack([ic_logE, ic_logI, ic_logR]).view(1, 3)
        return ics + t * yhat1
    
    net.apply_output_transform(output_transform)
    
    # Create model
    model = dde.Model(data, net)
    
    # Store trainable variables
    trainable_vars = {
        'log_beta': log_beta,
        'log_gamma': log_gamma,
        'log_sigma': log_sigma,
        'ic_logE': ic_logE,
        'ic_logI': ic_logI,
        'ic_logR': ic_logR
    }
    
    return model, trainable_vars, bc_names, bc_weights, t_physics


def train_model(model, trainable_vars, bc_weights, adam_iters, adam_lr, 
                lbfgs_maxiters, decay=None):
    """
    Train the DeepXDE model using ADAM followed by L-BFGS.
    
    Parameters:
    -----------
    model : dde.Model
        DeepXDE model
    trainable_vars : dict
        Dictionary of trainable variables
    bc_weights : list
        Weights for boundary conditions
    adam_iters : int
        Number of ADAM iterations
    adam_lr : float
        ADAM learning rate
    lbfgs_maxiters : int
        Maximum L-BFGS iterations
    decay : tuple or None
        Learning rate decay specification
        
    Returns:
    --------
    losshistory1, train_state1 : ADAM training results
    losshistory2, train_state2 : L-BFGS training results
    """
    # Combine loss weights: [3 PDE residuals] + [BC weights]
    loss_weights = [1.0, 1.0, 1.0] + bc_weights
    
    # External trainable variables
    external_vars = list(trainable_vars.values())
    
    # Variable callback for monitoring
    variable_callback = dde.callbacks.VariableValue(
        var_list=external_vars,
        period=5000,
        filename=None
    )
    
    # ADAM optimization
    print(f"Starting ADAM optimization ({adam_iters} iterations)...")
    model.compile(
        optimizer="adam",
        lr=adam_lr,
        loss_weights=loss_weights,
        external_trainable_variables=external_vars,
        decay=decay
    )
    losshistory1, train_state1 = model.train(
        iterations=adam_iters,
        callbacks=[variable_callback]
    )
    
    # L-BFGS optimization
    print(f"\nStarting L-BFGS optimization (max {lbfgs_maxiters} iterations)...")
    dde.optimizers.set_LBFGS_options(maxiter=lbfgs_maxiters)
    model.compile(
        optimizer="L-BFGS",
        loss_weights=loss_weights,
        external_trainable_variables=external_vars
    )
    losshistory2, train_state2 = model.train(callbacks=[variable_callback])
    
    return losshistory1, train_state1, losshistory2, train_state2


def evaluate_model(model, trainable_vars, t_physics, seir_ode_func, 
                   beta_true, gamma_true, sigma_true):
    """
    Evaluate model performance: parameter inference and physics residuals.
    
    Returns:
    --------
    results : dict
        Dictionary containing parameter estimates and residuals
    """
    # Extract parameter estimates
    beta_hat = torch.exp(trainable_vars['log_beta']).detach().cpu().numpy()
    gamma_hat = torch.exp(trainable_vars['log_gamma']).detach().cpu().numpy()
    sigma_hat = torch.exp(trainable_vars['log_sigma']).detach().cpu().numpy()
    
    print(f"\nParameter Inference Results:")
    print(f"True:      beta={beta_true:.4f}, gamma={gamma_true:.4f}, sigma={sigma_true:.4f}")
    print(f"Predicted: beta={beta_hat:.4f}, gamma={gamma_hat:.4f}, sigma={sigma_hat:.4f}")
    
    # Compute physics residuals
    phys_resids = model.predict(t_physics, operator=seir_ode_func)
    resid_norms = [(r ** 2).mean() for r in phys_resids]
    print(f"\nPhysics-Residual MSEs:")
    print(f"  E: {resid_norms[0]:.6f}")
    print(f"  I: {resid_norms[1]:.6f}")
    print(f"  R: {resid_norms[2]:.6f}")
    
    return {
        'beta_hat': beta_hat,
        'gamma_hat': gamma_hat,
        'sigma_hat': sigma_hat,
        'resid_E': resid_norms[0],
        'resid_I': resid_norms[1],
        'resid_R': resid_norms[2]
    }


def plot_results(model, t_physics, ts_obs, x_obs, orig_data, t_max, output_dir):
    """
    Create diagnostic plots: trajectories in original and log scale.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Get predictions
    yhat_log = model.predict(t_physics)  # Log scale
    yhat_orig = np.exp(yhat_log)  # Original scale
    
    # Get true trajectories
    truth = orig_data.query(f"t <= {t_max}")
    
    # Plot 1: Original scale
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=150)
    components = ['E', 'I', 'R']
    colors = ['blue', 'green', 'red']
    
    for i, (comp, color, ax) in enumerate(zip(components, colors, axes)):
        # Predictions
        ax.plot(t_physics.flatten(), yhat_orig[:, i], 
                label=f'{comp} Predicted', color=color, linewidth=2)
        
        # True trajectory
        ax.plot(truth.t, truth[f'{comp}_true'], 
                label=f'{comp} True', color=color, linestyle='--', linewidth=1.5)
        
        # Observations (if available)
        obs_vals = np.exp(x_obs[:, i])
        valid_obs = ~np.isnan(obs_vals)
        if np.any(valid_obs):
            ax.scatter(ts_obs[valid_obs], obs_vals[valid_obs],
                      label=f'{comp} Observed', color=color, marker='x', s=50, alpha=0.7)
        
        ax.set_title(f'Component {comp}', fontsize=12)
        ax.set_xlabel('Time', fontsize=10)
        ax.set_ylabel('Value', fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/trajectories_original_scale.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # Plot 2: Log scale
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=150)
    
    for i, (comp, color, ax) in enumerate(zip(components, colors, axes)):
        # Predictions
        ax.plot(t_physics.flatten(), yhat_log[:, i],
                label=f'log({comp}) Predicted', color=color, linewidth=2)
        
        # True trajectory
        ax.plot(truth.t, np.log(truth[f'{comp}_true']),
                label=f'log({comp}) True', color=color, linestyle='--', linewidth=1.5)
        
        # Observations (if available)
        valid_obs = ~np.isnan(x_obs[:, i])
        if np.any(valid_obs):
            ax.scatter(ts_obs[valid_obs], x_obs[valid_obs, i],
                      label=f'log({comp}) Observed', color=color, marker='x', s=50, alpha=0.7)
        
        ax.set_title(f'log({comp})', fontsize=12)
        ax.set_xlabel('Time', fontsize=10)
        ax.set_ylabel('Log Value', fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/trajectories_log_scale.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nPlots saved to {output_dir}/")


def save_results(output_dir, results, model, t_physics, ts_obs, x_obs, args):
    """
    Save all results to files.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Parameter estimates
    params_df = pd.DataFrame({
        'beta': [results['beta_hat']],
        'gamma': [results['gamma_hat']],
        'sigma': [results['sigma_hat']],
        'resid_E': [results['resid_E']],
        'resid_I': [results['resid_I']],
        'resid_R': [results['resid_R']]
    })
    params_df.to_csv(f"{output_dir}/parameter_estimates.csv", index=False)
    
    # 2. Predictions at physics points
    yhat_log = model.predict(t_physics)
    yhat_orig = np.exp(yhat_log)
    preds_df = pd.DataFrame({
        't': t_physics.flatten(),
        'log_E': yhat_log[:, 0],
        'log_I': yhat_log[:, 1],
        'log_R': yhat_log[:, 2],
        'E': yhat_orig[:, 0],
        'I': yhat_orig[:, 1],
        'R': yhat_orig[:, 2]
    })
    preds_df.to_csv(f"{output_dir}/predictions.csv", index=False)
    
    # 3. Observations used
    obs_df = pd.DataFrame({
        't': ts_obs.flatten(),
        'log_E_obs': x_obs[:, 0],
        'log_I_obs': x_obs[:, 1],
        'log_R_obs': x_obs[:, 2]
    })
    obs_df.to_csv(f"{output_dir}/observations.csv", index=False)
    
    # 4. Configuration
    config_df = pd.DataFrame({
        'parameter': ['beta_true', 'gamma_true', 'sigma_true', 'alpha', 'seed', 
                      't_max', 'd_obs', 'lmbda', 'lmbda_t0', 'adam_iters', 
                      'lbfgs_maxiters', 'layer_sizes'],
        'value': [args.beta, args.gamma, args.sigma, args.alpha, args.seed,
                  args.t_max, args.d_obs, args.lmbda, args.lmbda_t0, 
                  args.adam_iters, args.lbfgs_maxiters, args.layer_sizes]
    })
    config_df.to_csv(f"{output_dir}/config.csv", index=False)
    
    print(f"Results saved to {output_dir}/")


def main():
    """Main execution function."""
    # Parse arguments
    args = parse_args()
    
    # Parse component observations
    comp_obs = [x.strip().lower() == 'true' for x in args.comp_obs.split(',')]
    if len(comp_obs) != 3:
        raise ValueError("comp_obs must specify 3 values (E,I,R)")
    
    # Parse layer sizes
    layer_sizes = [int(x) for x in args.layer_sizes.split(',')]
    
    # Parse decay
    if args.decay.lower() == 'none':
        decay = None
    elif args.decay.lower() == 'exponential':
        decay = ("exponential", 0.9 ** (1 / 5000.0))
    else:
        decay = None
    
    print("=" * 70)
    print("DeepXDE SEIR PINN - Configuration")
    print("=" * 70)
    print(f"True parameters: beta={args.beta}, gamma={args.gamma}, sigma={args.sigma}")
    print(f"Noise level: alpha={args.alpha}")
    print(f"Seed: {args.seed}")
    print(f"Time range: [0, {args.t_max}]")
    print(f"Observation density: {args.d_obs} obs/time unit")
    print(f"Observed components: E={comp_obs[0]}, I={comp_obs[1]}, R={comp_obs[2]}")
    print(f"Loss weights: lambda={args.lmbda}, lambda_t0={args.lmbda_t0}")
    print(f"Network architecture: {layer_sizes}")
    print(f"Optimization: ADAM({args.adam_iters} iters) + L-BFGS({args.lbfgs_maxiters} max iters)")
    print("=" * 70)
    
    # Load data
    print("\nLoading data...")
    ts_obs, x_obs, orig_data = load_seir_data(
        args.data_path, args.beta, args.gamma, args.sigma, 
        args.alpha, args.seed, args.t_max, args.d_obs, comp_obs
    )
    print(f"Loaded {len(ts_obs)} observations")
    
    # Create model
    print("\nCreating DeepXDE model...")
    n_physics = int((args.t_max - 0.0) * 40) + 1
    model, trainable_vars, bc_names, bc_weights, t_physics = create_seir_model(
        args.t_max, ts_obs, x_obs, n_physics, args.lmbda, args.lmbda_t0,
        layer_sizes, activation='tanh', seed=args.seed
    )
    print(f"Created model with {n_physics} physics collocation points")
    print(f"Boundary conditions: {bc_names}")
    
    # Train model
    print("\nTraining model...")
    losshistory1, train_state1, losshistory2, train_state2 = train_model(
        model, trainable_vars, bc_weights, args.adam_iters, args.adam_lr,
        args.lbfgs_maxiters, decay=decay
    )
    
    # Get SEIR ODE function for evaluation
    # We need to recreate it here for evaluation purposes
    log_beta = trainable_vars['log_beta']
    log_gamma = trainable_vars['log_gamma']
    log_sigma = trainable_vars['log_sigma']
    
    def seir_ode_eval(t, y):
        log_E, log_I, log_R = y[:, 0:1], y[:, 1:2], y[:, 2:3]
        E = torch.exp(log_E)
        I = torch.exp(log_I)
        R = torch.exp(log_R)
        S = 1.0 - (E + I + R)
        beta = torch.exp(log_beta)
        gamma = torch.exp(log_gamma)
        sigma = torch.exp(log_sigma)
        dlogE_dt = dde.grad.jacobian(y, t, i=0)
        dlogI_dt = dde.grad.jacobian(y, t, i=1)
        dlogR_dt = dde.grad.jacobian(y, t, i=2)
        dE_dt = beta * S * I - sigma * E
        dI_dt = sigma * E - gamma * I
        dR_dt = gamma * I
        dlogE_dt_ode = dE_dt / E
        dlogI_dt_ode = dI_dt / I
        dlogR_dt_ode = dR_dt / R
        return [
            dlogE_dt - dlogE_dt_ode,
            dlogI_dt - dlogI_dt_ode,
            dlogR_dt - dlogR_dt_ode
        ]
    
    # Evaluate model
    print("\nEvaluating model...")
    results = evaluate_model(
        model, trainable_vars, t_physics, seir_ode_eval,
        args.beta, args.gamma, args.sigma
    )
    
    # Create output directory name
    obs_desc = f"_E={comp_obs[0]}_I={comp_obs[1]}_R={comp_obs[2]}"
    output_dir = f"{args.output_dir}/DeepXDE_SEIR_beta={args.beta}_gamma={args.gamma}_sigma={args.sigma}_alpha={args.alpha}_seed={args.seed}_TM={args.t_max}_lmbda={args.lmbda}{obs_desc}"
    
    # Save results
    save_results(output_dir, results, model, t_physics, ts_obs, x_obs, args)
    
    # Plot results
    plot_results(model, t_physics, ts_obs, x_obs, orig_data, args.t_max, output_dir)
    
    print("\n" + "=" * 70)
    print("Training complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
