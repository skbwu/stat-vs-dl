"""
SEIR PINN using DeepXDE framework
Based on the Lorenz DeepXDE prototyping notebook structure
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# Set DeepXDE to use PyTorch backend
os.environ["DDE_BACKEND"] = "pytorch"
import deepxde as dde
import torch

# ============================================================================
# SETTINGS AND HYPERPARAMETERS
# ============================================================================

# Neural network architecture
layer_sizes = [1] + [40] * 3 + [3]  # Input: time (1D), Output: [log_E, log_I, log_R] (3D)

# Loss function weights
lmbda = 100.0       # L2 data error weight
lmbda_t0 = 100.0    # Initial condition weight (soft constraint at t=0)

# Learning rate and optimization settings
adam_lr = 1e-3
adam_iters_phase1 = 1000  # Data-only warm start
adam_iters_phase2 = 2000  # Physics-informed training
decay = None  # or ("exponential", 0.9 ** (1 / 5000.0))

# Data settings
d_obs = 40 / 60     # observations per unit time
t_max = 60.0        # max time

# Which components are observed? [E, I, R]
comp_obs = [True, True, True]  # Change to [False, True, True] to test missing E

# True parameter values (for reference)
beta_true = 0.2
gamma_true = 0.08
sigma_true = 0.1

# ============================================================================
# LOAD DATA
# ============================================================================

# For this example, we'll need actual data
# Replace this path with your actual SEIR data
# Expected format: columns = ["t", "E_obs", "I_obs", "R_obs", "E_true", "I_true", "R_true"]
alpha = 0.15
seed = 0
os.chdir('/Users/shihaoyang/Workspace/pigp/pypigp')
DATA_PATH = f"tfpigp/data/logSEIR_beta={beta_true}_gamma={gamma_true}_sigma={sigma_true}_alpha={alpha}_seed={seed}.csv"

raw_data = pd.read_csv(DATA_PATH).query(f"t <= {t_max}")
obs_data = raw_data.iloc[::int((raw_data.index.shape[0] - 1) / (d_obs * t_max))]

# Extract time and observations
ts_obs = obs_data.t.values.astype(np.float32).reshape(-1, 1)
x_obs = obs_data[["E_obs", "I_obs", "R_obs"]].to_numpy().astype(np.float32)



# Apply log transform (DeepXDE will work in log-space)
x_obs = np.log(x_obs)

# Make certain components missing if necessary
for i, comp_obs_val in enumerate(comp_obs):
    if comp_obs_val != True:
        x_obs[:, i] = np.nan

print(f"Loaded data: {len(ts_obs)} observations from t=0 to t={t_max}")
print(f"Observable components: E={comp_obs[0]}, I={comp_obs[1]}, R={comp_obs[2]}")


# plot
data = obs_data
# import matplotlib.pyplot as plt
# plt.figure(figsize=(12, 8))
# for comp, color in zip(["E", "I", "R"], ["blue", "green", "red"]):
#     plt.scatter(data["t"], data[f"{comp}_obs"], label=f"{comp} Observed", color=color, marker='x')
#     plt.plot(data["t"], data[f"{comp}_true"], label=f"{comp} True", color=color, linestyle='--')
# plt.title("E, I, R Observations vs. Ground Truth")
# plt.xlabel("Time")
# plt.ylabel("Value")
# plt.legend()
# plt.grid(True)
# plt.show()

# ============================================================================
# DEEPXDE SETUP
# ============================================================================

# Set seeds for reproducibility
dde.config.set_random_seed(858)
torch.random.manual_seed(858)

# Physics collocation points
n_physics = int((t_max - 0.0) * 5) + 1 # Note: density at 301 to be comparable with MAGI
t_physics = np.linspace(0.0, t_max, n_physics).reshape(-1, 1)

# Create time domain geometry
geom = dde.geometry.TimeDomain(0.0, t_max)

# ============================================================================
# TRAINABLE PARAMETERS (log-transformed)
# ============================================================================

# Initialize trainable parameters (in log space for stability)
log_beta = dde.Variable(np.float32(np.log(0.5)))    # exp(0) = 1.0 initial guess
log_gamma = dde.Variable(np.float32(np.log(0.2)))
log_sigma = dde.Variable(np.float32(np.log(0.3)))

# ============================================================================
# SEIR ODE SYSTEM (in log-space)
# ============================================================================

def seir_ode(t, y):
    """
    SEIR dynamics in log-space.

    y: (N, 3) = [log_E, log_I, log_R], each as a 2D column vector
    Returns 3 2D column vector physics-based residuals: [r_E, r_I, r_R]

    SEIR equations (original scale):
    dE/dt = beta * S * I - sigma * E
    dI/dt = sigma * E - gamma * I
    dR/dt = gamma * I
    S = 1 - E - I - R (deterministic)

    Log-space equations:
    d(log E)/dt = (beta * S * I - sigma * E) / E = beta * S * (I/E) - sigma
    d(log I)/dt = (sigma * E - gamma * I) / I = sigma * (E/I) - gamma
    d(log R)/dt = gamma * I / R
    """
    # Extract log values
    log_E, log_I, log_R = y[:, 0:1], y[:, 1:2], y[:, 2:3]

    # Compute Jacobians via autograd
    dlogE_dt = dde.grad.jacobian(y, t, i=0)
    dlogI_dt = dde.grad.jacobian(y, t, i=1)
    dlogR_dt = dde.grad.jacobian(y, t, i=2)

    # Convert to original scale
    E = torch.exp(log_E)
    I = torch.exp(log_I)
    R = torch.exp(log_R)

    # Compute S deterministically, with clamping to prevent negative values
    S = torch.clamp(1.0 - E - I - R, min=1e-8)

    # Get current parameter values (back to original scale)
    beta_cur = torch.exp(log_beta)
    gamma_cur = torch.exp(log_gamma)
    sigma_cur = torch.exp(log_sigma)

    # Compute physics residuals in log-space with epsilon for numerical stability
    # Use larger epsilon for very small compartments like R
    eps = 1e-6
    eps_large = 1e-4  # Larger epsilon for R which can be very small
    
    # d(log E)/dt should equal: beta * S * (I/E) - sigma
    # Rewrite to avoid division: d(log E)/dt = (beta * S * I - sigma * E) / E
    dE_dt_physics = beta_cur * S * I - sigma_cur * E
    residual_E = dlogE_dt - dE_dt_physics / torch.clamp(E, min=eps)

    # d(log I)/dt should equal: sigma * (E/I) - gamma  
    # Rewrite: d(log I)/dt = (sigma * E - gamma * I) / I
    dI_dt_physics = sigma_cur * E - gamma_cur * I
    residual_I = dlogI_dt - dI_dt_physics / torch.clamp(I, min=eps)

    # d(log R)/dt should equal: gamma * I / R
    # Rewrite: d(log R)/dt = (gamma * I) / R
    # Clamp R more aggressively since it starts very small
    dR_dt_physics = gamma_cur * I
    residual_R = dlogR_dt - dR_dt_physics / torch.clamp(R, min=eps_large)
    
    # === DIAGNOSTIC PRINTS FOR RESIDUAL TESTING ===
    # Uncomment to debug residual values
    # if torch.rand(1).item() < 0.001:  # Print ~0.1% of the time to avoid spam
    # print("\n[RESIDUAL DEBUG]")
    # print(f"  E range: [{E.min().item():.2e}, {E.max().item():.2e}]")
    # print(f"  I range: [{I.min().item():.2e}, {I.max().item():.2e}]")
    # print(f"  R range: [{R.min().item():.2e}, {R.max().item():.2e}]")
    # print(f"  S range: [{S.min().item():.2e}, {S.max().item():.2e}]")
    # print(f"estimated initials: E(0)={E[0].item():.2e}, I(0)={I[0].item():.2e}, R(0)={R[0].item():.2e}")
    # print(f"estimated whole R series: {R.detach().cpu().numpy().flatten()}")
    # print(f"  residual_E: mean={residual_E.abs().mean().item():.2e}, max={residual_E.abs().max().item():.2e}")
    # print(f"  residual_I: mean={residual_I.abs().mean().item():.2e}, max={residual_I.abs().max().item():.2e}")
    # print(f"  residual_R: mean={residual_R.abs().mean().item():.2e}, max={residual_R.abs().max().item():.2e}")

    return [residual_E, residual_I, residual_R]

# ============================================================================
# BOUNDARY CONDITIONS (SOFT CONSTRAINTS FOR NOISY DATA)
# ============================================================================

# Learnable initial conditions at t=0
icE = dde.Variable(initial_value=x_obs[0, 0] if ~np.isnan(x_obs[0, 0]) else -2.0)
icI = dde.Variable(initial_value=x_obs[0, 1] if ~np.isnan(x_obs[0, 1]) else -2.5)
icR = dde.Variable(initial_value=x_obs[0, 2] if ~np.isnan(x_obs[0, 2]) else -3.0)

# Store BCs, names, and weights
bcs = []
bc_names = []
bc_weights = []

# Add initial conditions at t=0 as soft constraints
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

# Add observed data as soft constraints (excluding t=0)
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

# ============================================================================
# CREATE DEEPXDE MODEL
# ============================================================================

# Create PDE problem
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
    activation="tanh",
    kernel_initializer="Glorot uniform"
)

# Apply output transform to respect learnable initial conditions
# NN2(t) = IC_learnable + t * NN1(t)
def output_transform(t, yhat1):
    ics = torch.stack([icE, icI, icR]).view(1, 3)
    return ics + t * yhat1

net.apply_output_transform(output_transform)

# Create model
model = dde.Model(data, net)

# ============================================================================
# TRAINING
# ============================================================================

# Loss weights: [3 physics residuals] + [BC constraints]
loss_weights = [1.0, 1.0, 1.0] + bc_weights

# External trainable variables
external_trainable_variables = [log_beta, log_gamma, log_sigma, icE, icI, icR]

# Callback to monitor parameter values
variable_callback = dde.callbacks.VariableValue(
    var_list=external_trainable_variables,
    period=5000,
    filename=None
)

# ============================================================================
# VERBOSE OUTPUT: INSPECT INITIAL STATE
# ============================================================================

print("\n" + "="*70)
print("INITIAL STATE BEFORE TRAINING")
print("="*70)

print("\nTrainable Parameters (log-scale):")
print(f"  log_beta  = {log_beta.detach().cpu().numpy():.6f} => beta  = {np.exp(log_beta.detach().cpu().numpy()):.6f} (true: {beta_true})")
print(f"  log_gamma = {log_gamma.detach().cpu().numpy():.6f} => gamma = {np.exp(log_gamma.detach().cpu().numpy()):.6f} (true: {gamma_true})")
print(f"  log_sigma = {log_sigma.detach().cpu().numpy():.6f} => sigma = {np.exp(log_sigma.detach().cpu().numpy()):.6f} (true: {sigma_true})")

print("\nLearnable Initial Conditions (log-scale):")
print(f"  icE = {icE.detach().cpu().numpy():.6f} => E(0) = {np.exp(icE.detach().cpu().numpy()):.6f}")
print(f"  icI = {icI.detach().cpu().numpy():.6f} => I(0) = {np.exp(icI.detach().cpu().numpy()):.6f}")
print(f"  icR = {icR.detach().cpu().numpy():.6f} => R(0) = {np.exp(icR.detach().cpu().numpy()):.6f}")

print("\nBoundary Conditions:")
for i, name in enumerate(bc_names):
    print(f"  BC {i}: {name} (weight={bc_weights[i]})")

print("\nLoss Components (indices in loss vector):")
print(f"  [0]: Physics residual for E equation")
print(f"  [1]: Physics residual for I equation")
print(f"  [2]: Physics residual for R equation")
for i, name in enumerate(bc_names):
    print(f"  [{i+3}]: BC loss for {name}")

print(f"\nTotal loss weights: {loss_weights}")

print('seir_ode function check:')
# Test seir_ode function at a sample point
t_test = torch.tensor([[0.0]], dtype=torch.float32, requires_grad=True)
y_test = torch.tensor([[icE.detach().cpu(), icI.detach().cpu(), icR.detach().cpu()]], 
                      dtype=torch.float32, requires_grad=True)

print(f"\nTesting residuals at t=0.0 with initial conditions:")
print(f"  Input: log_E={y_test[0,0].item():.6f}, log_I={y_test[0,1].item():.6f}, log_R={y_test[0,2].item():.6f}")
print(f"  Converted: E={np.exp(y_test[0,0].item()):.6f}, I={np.exp(y_test[0,1].item()):.6f}, R={np.exp(y_test[0,2].item()):.6f}")


# ============================================================================
# PHASE 1: WARM START WITH DATA ONLY (NO PHYSICS)
# ============================================================================

print("\n" + "="*70)
print("PHASE 1: WARM START - DATA FITTING ONLY")
print("="*70)
print("Training on observed data without physics constraints...")
print("This avoids numerical issues by keeping predictions in reasonable ranges.\n")

# Phase 1: Zero out physics loss weights, keep only data constraints
loss_weights_phase1 = [0.0, 0.0, 0.0] + bc_weights

model.compile(
    optimizer="adam",
    lr=adam_lr,
    loss_weights=loss_weights_phase1,
    external_trainable_variables=external_trainable_variables,
    decay=decay
)

losshistory_phase1, train_state_phase1 = model.train(
    iterations=adam_iters_phase1,
    callbacks=[variable_callback]
)

print("\n" + "="*70)
print("PHASE 1 COMPLETE - PRINT PARAMETER ESTIMATES")
print("="*70)

# Parameter estimates
beta_hat = torch.exp(log_beta).detach().cpu().numpy()
gamma_hat = torch.exp(log_gamma).detach().cpu().numpy()
sigma_hat = torch.exp(log_sigma).detach().cpu().numpy()

print(f"\nParameter Inference (should have no change):")
print(f"True:      beta={beta_true:.4f}, gamma={gamma_true:.4f}, sigma={sigma_true:.4f}")
print(f"Estimated: beta={beta_hat:.4f}, gamma={gamma_hat:.4f}, sigma={sigma_hat:.4f}")

print("PHASE 1 COMPLETE - VISUALIZING DATA FIT")
print("="*70)

# Get Phase 1 predictions
yhat_phase1 = model.predict(t_physics)
log_E_phase1, log_I_phase1, log_R_phase1 = yhat_phase1[:, 0], yhat_phase1[:, 1], yhat_phase1[:, 2]

# Convert to original scale
E_phase1 = np.exp(log_E_phase1)
I_phase1 = np.exp(log_I_phase1)
R_phase1 = np.exp(log_R_phase1)
S_phase1 = 1.0 - E_phase1 - I_phase1 - R_phase1

print(f"\nPhase 1 prediction ranges (original scale):")
print(f"E: [{E_phase1.min():.6f}, {E_phase1.max():.6f}]")
print(f"I: [{I_phase1.min():.6f}, {I_phase1.max():.6f}]")
print(f"R: [{R_phase1.min():.6f}, {R_phase1.max():.6f}]")
print(f"S: [{S_phase1.min():.6f}, {S_phase1.max():.6f}]")

# Visualize Phase 1 results
fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=100)

for idx, (comp, color) in enumerate(zip(["E", "I", "R"], ["blue", "green", "red"])):
    ax = axes[idx // 2, idx % 2]
    
    # Predicted trajectory
    ax.plot(t_physics.flatten(), yhat_phase1[:, idx], label=f"log_{comp} (Phase 1 fit)", 
            color=color, linewidth=2)
    
    # Observed data
    if comp_obs[idx]:
        obs_vals = x_obs[:, idx]
        valid_idx = ~np.isnan(obs_vals)
        ax.scatter(ts_obs[valid_idx].flatten(), obs_vals[valid_idx],
                  label=f"log_{comp} observed", color=color, marker='x', s=50, alpha=0.7)
    
    # True trajectory
    if f"{comp}_true" in raw_data.columns:
        true_data = raw_data.query(f"t <= {t_max}")
        ax.plot(true_data.t, np.log(true_data[f"{comp}_true"]),
               label=f"log_{comp} true", color=color, linestyle='--', alpha=0.7)
    
    ax.set_xlabel("Time")
    ax.set_ylabel(f"log({comp})")
    ax.set_title(f"Phase 1: {comp} (Data-Only Fit)")
    ax.legend()
    ax.grid(True, alpha=0.3)

ax = axes[1, 1]
ax.plot(t_physics.flatten(), S_phase1, label="S (Phase 1)", color="purple", linewidth=2)
if "S_true" in raw_data.columns:
    true_data = raw_data.query(f"t <= {t_max}")
    ax.plot(true_data.t, true_data.S_true, label="S true", color="purple", linestyle='--', alpha=0.7)
ax.set_xlabel("Time")
ax.set_ylabel("S")
ax.set_title("Phase 1: S (Derived from E+I+R)")
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("seir_phase1_data_fit.png", dpi=150, bbox_inches='tight')
print("\nPhase 1 plot saved as 'seir_phase1_data_fit.png'")
plt.show()

# ============================================================================
# PHASE 2: PHYSICS-INFORMED FINE-TUNING
# ============================================================================

print("\n" + "="*70)
print("PHASE 2: PHYSICS-INFORMED TRAINING")
print("="*70)
print("Now adding physics constraints to refine the solution...\n")

# Phase 2: Restore full physics loss weights
model.compile(
    optimizer="adam",
    lr=adam_lr,
    loss_weights=loss_weights,
    external_trainable_variables=external_trainable_variables,
    decay=("exponential", 0.9 ** (1 / 5000.0))
)

for _ in range(20):
    losshistory_phase2, train_state_phase2 = model.train(
        iterations=adam_iters_phase2,
        callbacks=[variable_callback]
    )

    # ============================================================================
    # FINAL RESULTS AFTER PHASE 2
    # ============================================================================

    # Parameter estimates
    beta_hat = torch.exp(log_beta).detach().cpu().numpy()
    gamma_hat = torch.exp(log_gamma).detach().cpu().numpy()
    sigma_hat = torch.exp(log_sigma).detach().cpu().numpy()

    print(f"\nParameter Inference:")
    print(f"True:      beta={beta_true:.4f}, gamma={gamma_true:.4f}, sigma={sigma_true:.4f}")
    print(f"Estimated: beta={beta_hat:.4f}, gamma={gamma_hat:.4f}, sigma={sigma_hat:.4f}")

    # Physics residual MSEs
    phys_resids = model.predict(t_physics, operator=seir_ode)
    resid_norms = [(r ** 2).mean() for r in phys_resids]
    print(f"\nPhysics Residual MSEs: E={resid_norms[0]:.6f}, I={resid_norms[1]:.6f}, R={resid_norms[2]:.6f}")

    # Get predictions
    yhat = model.predict(t_physics)
    log_E_pred, log_I_pred, log_R_pred = yhat[:, 0], yhat[:, 1], yhat[:, 2]

    # Convert to original scale
    E_pred = np.exp(log_E_pred)
    I_pred = np.exp(log_I_pred)
    R_pred = np.exp(log_R_pred)
    S_pred = 1.0 - E_pred - I_pred - R_pred

    # Check for NaN values
    has_nan = np.any(np.isnan(yhat))
    print(f"\nContains NaN values: {has_nan}")

    # ============================================================================
    # VISUALIZATION
    # ============================================================================

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=100)

    # Plot log-scale predictions
    for idx, (comp, color) in enumerate(zip(["E", "I", "R"], ["blue", "green", "red"])):
        ax = axes[idx // 2, idx % 2]

        # Predicted trajectory
        ax.plot(t_physics.flatten(), yhat[:, idx], label=f"log_{comp} predicted", color=color, linewidth=2)

        # Observed data (if available)
        if comp_obs[idx]:
            obs_vals = x_obs[:, idx]
            valid_idx = ~np.isnan(obs_vals)
            ax.scatter(ts_obs[valid_idx].flatten(), obs_vals[valid_idx],
                    label=f"log_{comp} observed", color=color, marker='x', s=50, alpha=0.7)

        # True trajectory (if available in data)
        if f"{comp}_true" in raw_data.columns:
            true_data = raw_data.query(f"t <= {t_max}")
            ax.plot(true_data.t, np.log(true_data[f"{comp}_true"]),
                label=f"log_{comp} true", color=color, linestyle='--', alpha=0.7)

        ax.set_xlabel("Time")
        ax.set_ylabel(f"log({comp})")
        ax.set_title(f"Final: {comp} (Physics-Informed)")
        ax.legend()
        ax.grid(True, alpha=0.3)

    # Plot S (deterministic)
    ax = axes[1, 1]
    ax.plot(t_physics.flatten(), S_pred, label="S predicted", color="purple", linewidth=2)
    if "S_true" in raw_data.columns:
        true_data = raw_data.query(f"t <= {t_max}")
        ax.plot(true_data.t, true_data.S_true, label="S true", color="purple", linestyle='--', alpha=0.7)
    ax.set_xlabel("Time")
    ax.set_ylabel("S")
    ax.set_title("Final: S (Physics-Informed)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("seir_phase2_final_results.png", dpi=150, bbox_inches='tight')
    plt.show()

