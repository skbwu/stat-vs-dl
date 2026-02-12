import numpy as np
import pandas as pd
import os, sys, math
from scipy.special import logsumexp

# import DeepXDE + set PyTorch as our main backend
os.environ["DDE_BACKEND"] = "pytorch"
import deepxde as dde
dde.config.set_default_float("float64")
import torch
torch.set_default_device("cpu")


#### PARSING COMMAND-LINE ARGUMENTS!

# we will only take in a command-line argument between 0 and 949 (inclusive)
setting_idx = int(sys.argv[1])

# load in our wish list of settings
pinn_forecasting_args = pd.read_csv("results/pinn_forecasting_args.csv")

# get the settings for this setting_idx
E, lmbda, layer_size, decay, optimizer, seed = pinn_forecasting_args.loc[setting_idx]

# translating to inputs
layer_sizes = [1, 40, 40, 40, 3] if layer_size == 40 else [1, 512, 512, 512, 3]
lmbda_t0 = lmbda
adam_iters = 300000 if decay == "exponential" else 60000
decay = ("exponential", 0.9 ** (1 / 5000.0)) if decay == "exponential" else None

# which components are observed? Try all obs, then suppose E is unobserved (of E, I, R)
comp_obs = [E, True, True]

# what's our folder name for these settings?
foldername = f"E={comp_obs[0]}_ls={layer_sizes[1]}_lmbda={lmbda}_decay={decay[0] if decay is not None else decay}_seed={seed}"
if foldername not in os.listdir("results/pinn_forecasting"):
    os.mkdir(f"results/pinn_forecasting/{foldername}")
    
    
#### LOADING THE DATA (UNNOISED + NOISED)

# initial data settings
d_obs = 20 # no. of observations per unit time (doubled for forecasting purposes)
t_max = 2.0 # simulate observations from T=0 to T=2 FOR THE IN-SAMPLE OBSERVATIONS.

# load in our data, thinning based on desired number of noisy observations
PATH = f"data/logSEIR_beta=6.0_gamma=0.6_sigma=1.8_alpha=0.15_seed={seed}.csv"
raw_data = pd.read_csv(PATH).query(f"t <= {t_max}")
obs_data = raw_data.iloc[::int((raw_data.index.shape[0] - 1) / (d_obs * t_max))]

# extract out the time vector + noisy observations
ts_obs = obs_data.t.values.astype(np.float64).reshape(-1, 1)
x_obs = obs_data[["E_obs", "I_obs", "R_obs"]].to_numpy().astype(np.float64)

# apply a log-transform
x_obs = np.log(x_obs)

# make certain components missing if necessary
for i, comp_obs_val in enumerate(comp_obs):
    if comp_obs_val != True:
        x_obs[:,i] = np.nan
        
# how far are we forecasting into the future?
t_max_pred = 4.0

#### INSTANTIATING OUR DEEPXDE PROBLEM + PINN

# set seeds for reproducibility
dde.config.set_random_seed(858)
torch.random.manual_seed(858)

# neural network architecture controls
activation = "tanh"
kernel_initializer = "Glorot uniform"

# ADAM optimization controls (we'll do LBFGS afterwards)
adam_lr = 1e-3

# LBFGS controls (fixed)
lbfgs_maxiters = 10000

# what physics points are evaluating our physics losses at? ACCOUNTING FOR THE FORECASTING REGION!
n_physics = int((t_max_pred - 0.0) * 40) + 1
t_physics = np.linspace(0.0, t_max_pred, n_physics).reshape(-1, 1) # 2D column.

# create our time domain geometry class (accounting for the forecasting region)
geom = dde.geometry.TimeDomain(0.0, t_max_pred)

# instantiate our trainable ODE parameters: should be (6.0, 0.6, 1.8)
log_beta, log_gamma, log_sigma = dde.Variable(0.0), dde.Variable(0.0), dde.Variable(0.0)

# put an epsilon for numerical precision + LSE equivalent.
epsilon = 1e-8; MAX_LSE = math.log(1.0 - epsilon)

# define the SEIR PDE/ODE system.
def seir_ode(t, y):
  '''
  y: (N, 3) = [log_E, log_I, log_R], each as a 2D column vector.
  Returns 3 2D column vector physics-based residuals: [r_E, r_I, r_R]

  NOTE: FOR THIS NOTEBOOK, WE WILL COMPUTE RESIDUALS ON THE LINEAR SCALE!
  - this is to avoid dividing by small numbers such as I.
  '''
  # extract the values of X, Y, Z
  logE, logI, logR = y[:,0:1], y[:,1:2], y[:,2:3]

  # compute Jacobians via autograd wrapper.
  dlogE_dt = dde.grad.jacobian(y, t, i=0)
  dlogI_dt = dde.grad.jacobian(y, t, i=1)
  dlogR_dt = dde.grad.jacobian(y, t, i=2)

  # compute our parameter values back to original scale.
  beta_cur = torch.exp(log_beta)
  gamma_cur = torch.exp(log_gamma)
  sigma_cur = torch.exp(log_sigma)

  '''
  I need to first compute S = 1.0 - E - I - R
  Equivalently: logS = log1p(-exp(logsumexp([logE, logI, logR])))
  '''
  lse = torch.logsumexp(torch.hstack([logE, logI, logR]), dim=1, keepdim=True)
  lse = lse.clamp(max=MAX_LSE)
  logS = torch.log1p(-1.0 * torch.exp(lse))

  # compute our original scale S, E, I, R
  S, E, I, R = torch.exp(logS), torch.exp(logE), torch.exp(logI), torch.exp(logR)

  # compute the autograd-implied derivatives on ORIGINAL SCALE! chain rule.
  dE_dt = dlogE_dt * E
  dI_dt = dlogI_dt * I
  dR_dt = dlogR_dt * R

  # SEIR Physics-Implied Residuals (original scale)
  dE_dt_physics = (beta_cur * S * I) - (sigma_cur * E)
  dI_dt_physics = (sigma_cur * E) - (gamma_cur * I)
  dR_dt_physics = gamma_cur * I

  # compute our residuals
  return [
      dE_dt - dE_dt_physics,
      dI_dt - dI_dt_physics,
      dR_dt - dR_dt_physics
  ]


'''
Note: we know for sure that index 0 corresponds to t=0!
- For SEIR, let's put initial conditions as learnable, but LOGIT SCALE!
- set zE = log(E/S) = log(E) - log(S).
'''
# first, let's try to compute logS noisy initial condition directly.
logS = np.log1p(
    -1.0 * np.exp(np.clip(logsumexp(x_obs[0]), a_min=None, a_max=MAX_LSE)))

# we'll put a different learnable-IC via BC constraint on t0. Let NaN's thru!
ic_zE = dde.Variable(
    initial_value = x_obs[0,0] - logS if np.isfinite(x_obs[0,0] - logS) else -5.0)
ic_zI = dde.Variable(
    initial_value = x_obs[0,1] - logS if np.isfinite(x_obs[0,1] - logS) else -5.0)
ic_zR = dde.Variable(
    initial_value = x_obs[0,2] - logS if np.isfinite(x_obs[0,2] - logS) else -5.0)

# everything will be stored as BCs because no hard-constraint on IC/BC (noisy!)
bcs = [] # dde.icbc.PointSetBC-type soft constraints
bc_names = [] # {t0, data}_{comp} so we don't index error.
bc_weights = [] # lmbda_t0 for t=0, lmbda otherwise.

# becuz we're doing fancy weighted aproach on t=0, split it from rest of data.
for i, var in enumerate(["logE", "logI", "logR"]):

  # if the t=0 is not nan, add this separate initial condition setup
  if ~np.isnan(x_obs[0,i]):
    bcs.append(
        dde.icbc.PointSetBC(
            points=np.array([[0.0]]),
            values=x_obs[0:1,i:i+1], component=i
        )
    )
    # increment names + weights too.
    bc_names.append(f"t0_{var}"); bc_weights.append(lmbda_t0)

# get the rest of our data (only the observed parts, if any) as BCs.
for i, var in enumerate(["logE", "logI", "logR"]):

  # which indices are observed for this component?
  vals = x_obs[1:,i:i+1]; obs_idxs = ~np.isnan(vals[:,0])
  if np.any(obs_idxs):
    bcs.append(
        dde.icbc.PointSetBC(
            points=ts_obs[1:,:][obs_idxs,:],
            values=vals[obs_idxs,:], component=i
        )
    )
    # increment names + weights too
    bc_names.append(f"data_{var}"); bc_weights.append(lmbda)

'''
For an apples-to-apples comparison, we will only evaluate physics errors at
the t_physics collocation points.
'''
# create our DeepXDE PDE object
data = dde.data.PDE(
    geometry=geom, pde=seir_ode, bcs=bcs,
    num_domain=0, num_boundary=0, anchors=t_physics
)

# neural network that will be used, transform to respect learnable IC
net = dde.nn.FNN(
    layer_sizes=layer_sizes,
    activation=activation,
    kernel_initializer=kernel_initializer
)

# NN2(t) = IC-learnable + t * NN1(t). This way, exact IC satisfaction.
def output_transform(t, yhat1):

  # get our current guesses for x0, y0, z0 as a row vector for broadcasting.
  ics = torch.stack([ic_zE, ic_zI, ic_zR]).view(1, 3)

  # compute our logits before the softmax for (E, I, R)
  z_EIR = ics + t * yhat1

  # but we need a reference col for S logits (just do all zeros)
  z_S = torch.zeros_like(z_EIR[:,:1])
  z_SEIR = torch.cat([z_S, z_EIR], dim=1)

  # logE, logI, logR after log-softmax(z_SEIR) to satisfy constraints.
  log_SEIR = torch.log_softmax(z_SEIR, dim=1)

  # return log_{E, I, R}
  return log_SEIR[:,1:4]


# pass in this transform
net.apply_output_transform(output_transform)
model = dde.Model(data, net)

'''
Order of loss_weights:
a. [PDE/ODE residuals (3)], governed by 1.0.
b. [t0 learnable ICs, treated as BCs (<=3)], governed by lmbda_t0
c. [observed data (<=3)], governed by lmbda
'''
# create our combined loss_weights list
loss_weights = [1.0, 1.0, 1.0] + bc_weights

# for testing purposes, see the learned values of our trainable parameters
external_trainable_variables = [
    log_beta, log_gamma, log_sigma, ic_zE, ic_zI, ic_zR]
variable_callback = dde.callbacks.VariableValue(
    var_list=external_trainable_variables, period=5000, filename=None
)


#### ADAM TRAINING

# 60K epochs of ADAM: can swap decay to None as the other variant.
model.compile(
    optimizer="adam", lr=adam_lr, loss_weights=loss_weights,
    external_trainable_variables=external_trainable_variables,
    decay=decay
)
# train on Adam
losshistory1, train_state1 = model.train(
    iterations=adam_iters, callbacks=[variable_callback]
)


#### SAVING POST-ADAM RESULTS

# 0. what are the log columns
if comp_obs[0]:
    logs_columns = ["physics_E", "physics_I", "physics_R", 
                    "l2_logE0", "l2_logI0", "l2_logR0", "l2_logE", "l2_logI", "l2_logR"]
else:
    logs_columns = ["physics_E", "physics_I", "physics_R", 
                    "l2_logI0", "l2_logR0", "l2_logI", "l2_logR"]

# 1. here are the ADAM logs (per 1K epochs)
logs = pd.DataFrame(
    np.array(losshistory1.loss_train), 
    columns=logs_columns)
logs.to_csv(f"results/pinn_forecasting/{foldername}/logs_adam.csv", index=False)

# 2. save the PINN weights after the last epoch of ADAM
model.save(f"results/pinn_forecasting/{foldername}/model_adam.ckpt")

# 3. save the post-ADAM estimate of thetahat
betahat = torch.exp(log_beta).detach().cpu().numpy()
gammahat = torch.exp(log_gamma).detach().cpu().numpy()
sigmahat = torch.exp(log_sigma).detach().cpu().numpy()
thetahats = pd.DataFrame({"beta" : [betahat], "gamma" : [gammahat], "sigma" : [sigmahat]})
thetahats.to_csv(f"results/pinn_forecasting/{foldername}/thetahats_adam.csv", index=False)

# 4. in-sample predictions of (logE, logI, Rlog)
preds = pd.DataFrame(data=np.hstack([ts_obs, model.predict(ts_obs)]), columns=["t", "logE", "logI", "logR"])
preds.to_csv(f"results/pinn_forecasting/{foldername}/in-sample_preds_adam.csv", index=False)

# 5. store the noisy observations
noisy_obs = pd.DataFrame(data=np.hstack([ts_obs, x_obs]), columns=["t", "logE", "logI", "logR"])
noisy_obs.to_csv(f"results/pinn_forecasting/{foldername}/noisy_obs.csv", index=False)

# 6. out-of-sample predictions of (logE, logI, logR)
oos_preds = pd.DataFrame(data=np.hstack([t_physics, model.predict(t_physics)]), columns=["t", "logE", "logI", "logR"])
oos_preds.to_csv(f"results/pinn_forecasting/{foldername}/oos_preds_adam.csv", index=False)

#### LBFGS TRAINING

# 10K epochs of LBFGS
dde.optimizers.set_LBFGS_options(maxiter=lbfgs_maxiters)
model.compile(
    optimizer="L-BFGS", loss_weights=loss_weights,
    external_trainable_variables=external_trainable_variables
)
# train on LBFGS
losshistory2, train_state2 = model.train(callbacks=[variable_callback])

#### SAVING POST-LBFGS RESULTS

# 1. here are the LBFGS logs (per 1K epochs)
logs = pd.DataFrame(
    np.array(losshistory2.loss_train), 
    columns=logs_columns)
logs.to_csv(f"results/pinn_forecasting/{foldername}/logs_lbfgs.csv", index=False)

# 2. save the PINN weights after the last epoch of LBFGS
model.save(f"results/pinn_forecasting/{foldername}/model_lbfgs.ckpt")

# 3. save the post-LBFGS estimate of thetahat
betahat = torch.exp(log_beta).detach().cpu().numpy()
gammahat = torch.exp(log_gamma).detach().cpu().numpy()
sigmahat = torch.exp(log_sigma).detach().cpu().numpy()
thetahats = pd.DataFrame({"beta" : [betahat], "gamma" : [gammahat], "sigma" : [sigmahat]})
thetahats.to_csv(f"results/pinn_forecasting/{foldername}/thetahats_lbfgs.csv", index=False)

# 4. in-sample predictions of (logE, logI, logR)
preds = pd.DataFrame(data=np.hstack([ts_obs, model.predict(ts_obs)]), columns=["t", "logE", "logI", "logR"])
preds.to_csv(f"results/pinn_forecasting/{foldername}/in-sample_preds_lbfgs.csv", index=False)

# 5. out-of-sample predictions of (logE, logI, logR)
oos_preds = pd.DataFrame(data=np.hstack([t_physics, model.predict(t_physics)]), columns=["t", "logE", "logI", "logR"])
oos_preds.to_csv(f"results/pinn_forecasting/{foldername}/oos_preds_lbfgs.csv", index=False)