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

# check macos
if os.uname().sysname == 'Darwin':
    myfloat = np.float32  # Use float64 on macOS to avoid precision issues
    os.chdir('/Users/shihaoyang/Workspace/pigp/pypigp')
else:
    myfloat = np.float64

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
DATA_PATH = f"tfpigp/data/logSEIR_beta={beta_true}_gamma={gamma_true}_sigma={sigma_true}_alpha={alpha}_seed={seed}.csv"

raw_data = pd.read_csv(DATA_PATH).query(f"t <= {t_max}")
obs_data = raw_data.iloc[::int((raw_data.index.shape[0] - 1) / (d_obs * t_max))]

# Extract time and observations
ts_obs = obs_data.t.values.astype(myfloat).reshape(-1, 1)
x_obs = obs_data[["E_obs", "I_obs", "R_obs"]].to_numpy().astype(myfloat)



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
log_beta = dde.Variable(myfloat(np.log(0.5)))    # exp(0) = 1.0 initial guess
log_gamma = dde.Variable(myfloat(np.log(0.2)))
log_sigma = dde.Variable(myfloat(np.log(0.3)))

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
# PHASE 1.5: OPTIMIZE PARAMETERS ONLY (FREEZE NEURAL NETWORK)
# ============================================================================

print("\n" + "="*70)
print("PHASE 1.5: PARAMETER WARM START (PURE PYTORCH)")
print("="*70)
print("Freezing neural network predictions and optimizing only log_beta, log_gamma, log_sigma...")
print("Using direct PyTorch optimization for true parameter-only optimization.\n")

# Get frozen predictions from Phase 1 network
y_frozen = torch.tensor(yhat_phase1, dtype=torch.float32)  # Frozen NN predictions
t_frozen = torch.tensor(t_physics.flatten(), dtype=torch.float32)

print(f"Frozen predictions shape: {y_frozen.shape}")
print(f"Time points shape: {t_frozen.shape}")

# Compute derivatives using finite differences (central differences)
def compute_derivatives_finite_diff(y, t):
    """
    Compute dy/dt using central finite differences.
    For interior points: dy/dt ≈ (y[i+1] - y[i-1]) / (t[i+1] - t[i-1])
    For boundaries: use forward/backward differences
    """
    n = len(t)
    dy_dt = torch.zeros_like(y)
    
    # Forward difference for first point
    dy_dt[0] = (y[1] - y[0]) / (t[1] - t[0])
    
    # Central differences for interior points
    for i in range(1, n-1):
        dy_dt[i] = (y[i+1] - y[i-1]) / (t[i+1] - t[i-1])
    
    # Backward difference for last point
    dy_dt[n-1] = (y[n-1] - y[n-2]) / (t[n-1] - t[n-2])
    
    return dy_dt

# Define physics loss function for frozen trajectory
def compute_physics_loss_frozen(log_beta_val, log_gamma_val, log_sigma_val):
    """
    Compute physics residuals for a frozen trajectory y(t).
    Only parameters are optimized, not the trajectory itself.
    """
    # Extract log values from frozen predictions
    log_E = y_frozen[:, 0:1]
    log_I = y_frozen[:, 1:2]
    log_R = y_frozen[:, 2:3]
    
    # Compute derivatives using finite differences
    dlogE_dt = compute_derivatives_finite_diff(log_E, t_frozen)
    dlogI_dt = compute_derivatives_finite_diff(log_I, t_frozen)
    dlogR_dt = compute_derivatives_finite_diff(log_R, t_frozen)
    
    # Convert to original scale
    E = torch.exp(log_E)
    I = torch.exp(log_I)
    R = torch.exp(log_R)
    
    # Compute S
    S = torch.clamp(1.0 - E - I - R, min=1e-8)
    
    # Get parameter values
    beta_cur = torch.exp(log_beta_val)
    gamma_cur = torch.exp(log_gamma_val)
    sigma_cur = torch.exp(log_sigma_val)
    
    # Compute physics residuals with epsilon for stability
    eps = 1e-6
    eps_large = 1e-4
    
    dE_dt_physics = beta_cur * S * I - sigma_cur * E
    residual_E = dlogE_dt - dE_dt_physics / torch.clamp(E, min=eps)
    
    dI_dt_physics = sigma_cur * E - gamma_cur * I
    residual_I = dlogI_dt - dI_dt_physics / torch.clamp(I, min=eps)
    
    dR_dt_physics = gamma_cur * I
    residual_R = dlogR_dt - dR_dt_physics / torch.clamp(R, min=eps_large)
    
    # Compute MSE for each residual
    loss_E = (residual_E ** 2).mean()
    loss_I = (residual_I ** 2).mean()
    loss_R = (residual_R ** 2).mean()
    
    total_loss = loss_E + loss_I + loss_R
    
    return total_loss, loss_E, loss_I, loss_R

# Setup PyTorch optimizer (L-BFGS for second-order optimization)
params_to_optimize = [log_beta, log_gamma, log_sigma]
for p in params_to_optimize:
    p.requires_grad = True

optimizer = torch.optim.LBFGS(params_to_optimize, lr=1.0, max_iter=20, history_size=10)

# Optimization loop
print("Starting L-BFGS optimization for parameters only...\n")
iteration = 0
max_iterations = 50

def closure():
    global iteration
    optimizer.zero_grad()
    loss, loss_E, loss_I, loss_R = compute_physics_loss_frozen(log_beta, log_gamma, log_sigma)
    loss.backward()
    
    if iteration % 10 == 0:
        beta_val = torch.exp(log_beta).item()
        gamma_val = torch.exp(log_gamma).item()
        sigma_val = torch.exp(log_sigma).item()
        print(f"Iter {iteration:3d} | Loss: {loss.item():.6e} | "
              f"beta={beta_val:.4f}, gamma={gamma_val:.4f}, sigma={sigma_val:.4f}")
    
    iteration += 1
    return loss

for i in range(max_iterations):
    optimizer.step(closure)
    if iteration >= max_iterations:
        break

print("\n" + "="*70)
print("PHASE 1.5 COMPLETE - PARAMETER ESTIMATES")
print("="*70)

beta_hat = torch.exp(log_beta).detach().cpu().numpy()
gamma_hat = torch.exp(log_gamma).detach().cpu().numpy()
sigma_hat = torch.exp(log_sigma).detach().cpu().numpy()

print(f"\nParameter Inference (after parameter warm start):")
print(f"True:      beta={beta_true:.4f}, gamma={gamma_true:.4f}, sigma={sigma_true:.4f}")
print(f"Estimated: beta={beta_hat:.4f}, gamma={gamma_hat:.4f}, sigma={sigma_hat:.4f}")

# Verify network predictions haven't changed
yhat_phase1_5 = model.predict(t_physics)
diff_phase1_1_5 = np.abs(yhat_phase1 - yhat_phase1_5).max()
print(f"\nMax difference in predictions between Phase 1 and Phase 1.5: {diff_phase1_1_5:.6e}")
print(f"(should be exactly zero since NN weights are frozen)")

# ============================================================================
# PHASE 2: PHYSICS-INFORMED FINE-TUNING (ALL VARIABLES)
# ============================================================================

print("\n" + "="*70)
print("PHASE 2: PHYSICS-INFORMED TRAINING (ALL VARIABLES)")
print("="*70)
print("Now training both neural network and parameters together with physics constraints...\n")

# Phase 2: Restore full training with all variables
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

