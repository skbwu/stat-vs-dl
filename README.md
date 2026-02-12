# Are Statistical Methods Obsolete in the Era of Deep Learning? A Study of ODE Inverse Problems
This repository accompanies the paper "Are Statistical Methods Obsolete in the Era of Deep Learning? A Study of ODE Inverse Problems."

**A note on data:** code for generating test datasets for the Lorenz system can be found at `magi-vs-vanherten-pinn/lorenz/data_generation.ipynb` and for the SEIR system at `magi-vs-vanherten-pinn/seir/magi/seir_simulation.py`.

**A note on dependencies:** the only packages that must be installed to run all code in this repository are the following, with the versions we used explicitly indicated꞉ `numpy=1.26.4`, `scipy=1.11.4`, `sklearn=1.5.2`, `tensorflow=2.18.0`, `tf_keras=2.18.0`, `tensorflow_probability=0.25.0`, `pandas=2.3.3`, `torch=2.10.0`, `deepxde=1.15.0`, `matplotlib=3.10.8`, `IPython=8.7.0`, and `tqdm=4.64.1`.

**A note on compute:** most computations in this paper were run on the FASRC Cannon cluster supported by the FAS Division of Science Research Computing Group at Harvard University using single-core instances of Intel Sapphire Rapids and Intel Cascade Lake CPUs, with a SLURM scheduler. Despite our code's compatibility with GPUs via `TensorFlow` and `TensorFlow Probability`, all jobs were run on CPUs. We include some of the `(...)_driver.sh` files we used to manage jobs with the SLURM system as examples of our workflow, but please alter these files accordingly to your own systems and clusters.

**Core MAGI Class**: the core `TensorFlow Probability`-powered MAGI class can be found at `{magi-vs-vanherten-pinn, magi-vs-deepxde-pinn}/lorenz/magi_v2.py` and `magi-vs-vanherten-pinn/seir/magi/magi_v2.py`. Please see the detailed comments there for granular implementation specifications. The `magi-vs-vanherten-pinn/lorenz/lorenz_magi_insample.py` script may be a good starting point for understanding the basic functionality of the MAGI class.

In this paper, we compared MAGI against the physics-informed neural network (PINN), implemented using two codebases to promote a fair comparison: (a) van Herten et al. (2022)'s [implementation](https://github.com/cianmscannell/pinns/tree/main) in `TensorFlow` and (b) Lu et al. (2021)'s [DeepXDE](https://deepxde.readthedocs.io/) package using `PyTorch` as the backend. For PINNs, we report the best-performing settings selected *post-hoc* to provide the srongest possible baseline, whereas MAGI requires no user-specified hyperparameter tuning in 3 of the 4 testbeds we consider (only SEIR with missing components uses manual hyperparameter tuning). As such, we organize the code in this repository into two main directories: `magi-vs-vanherten-pinn` and `magi-vs-deepxde-pinn`.

**A. Experiments with van Herten et al. (2022)'s implementation:** We begin with experiments comparing MAGI to van Herten et al. (2022)'s implementation of PINN. Within the `magi-vs-vanherten-pinn` directory,

- **Lorenz Experiments:** Within the `magi-vs-vanherten-pinn/lorenz` subdirectory:
  - The `src` folder contains the source code for the PINN's main class and helper modules, slightly modified from van Herten et al. (2022)'s implementation, which itself reproduces the Lorenz example from Lu et al. (2021)'s [DeepXDE](https://deepxde.readthedocs.io/en/stable/) package.
  - The `data_generation.ipynb` notebook generates synthetic Lorenz datasets on both testbed regimes.
  - 3D and 2D trajectory figures can be generated via the `regime_visualization.ipynb` notebook.
  - The `lorenz_magi_insample.py` script runs one MAGI in-sample experimental setting. All such settings can be executed via `sbatch lorenz_magi_insample_driver.sh`.
  - The `lorenz_magi_forecasting.py` script runs one MAGI forecasting experimental setting. All such settings can be executed via `sbatch lorenz_magi_forecasting_driver.sh`.
  - The `lorenz_pinn_insample.py` script runs one PINN in-sample experimental setting. All such settings can be executed via `sbatch lorenz_pinn_insample_driver.sh`.
  - The `lorenz_pinn_forecasting.py` script runs one PINN forecasting experimental setting. All such settings can be executed via `sbatch lorenz_pinn_forecasting_driver.sh`.
  - As examples of our workflow, we also include placeholder directories intended to store files such as raw results, SLURM errors/outputs, and figures for ease of reproducibility.
  - The `logger.ipynb` notebook summarizes all experiments' resultant metrics on parameter inference, trajectory reconstruction, etc. and stores the resultant summaries as `.csv` files for ease of visualization. For transparency, the `logs` folder contains the `.csv` log files we used to generate our boxplots in the paper.
  - The `visualizer.ipynb` notebook generates the results figures comparing MAGI vs. the PINN implementation based on van Herten et al. (2022).
  - Finally, the `pinn_over_time.ipynb` generates the figure in our paper that demonstrates how PINNs truly need many epochs of training before convergence.

- **SEIR Experiments:** Within the `magi-vs-vanherten-pinn/seir` subdirectory:
  - The `pinn/src` folder contains the source code for the PINN's main class and helper modules. It is a slightly-modified version of van Herten (2020)'s GitHub [repository](https://github.com/cianmscannell/pinns/tree/main), which itself reproduces the Lorenz example from Lu (2019)'s [DeepXDE](https://deepxde.readthedocs.io/en/stable/) package.
  - The `magi/seir_simulation.py` file generates synthetic SEIR datasets.
  - For PINN experiments, `pinn/seir_v2_pinn_main.py` houses the main experimental file, with `pinn/job.sh` used for running jobs at scale on high-performance cluster compute.
  - For MAGI experiments, `magi/seir_log_eir.py` and `magi/seir_log_missing_e.py` house the main experimental files for SEIR with fully-observed components and SEIR with the $E$ component missing, respectively. The `magi/visualization.py` file provides helper functions for initial sanity-check visualizations of the aforementioned experiments.
 - Logging is performed via `pinn/summary.py` and `magi/evaluation.py`, and visualizations can be generated with `pinn/camera_ready_pinn.py` and `magi/generate_tab_fig.py`.

**B. Experiments with Lu et al. (2021)'s DeepXDE implementation:** To further promote a fair comparison, we performed experiments comparing MAGI to Lu et al. (2021)'s widely-used DeepXDE implementation of PINN. Within the `magi-vs-deepxde-pinn` directory:

- **Lorenz Experiments:** Within the `magi-vs-deepxde-pinn/lorenz` subdirectory:
  - MAGI in-sample experiments are run via `lorenz_magi_insample.py` and `lorenz_magi_insample_driver.sh`, and MAGI forecasting experiments are run via `lorenz_magi_forecasting.py` and `lorenz_magi_forecasting_driver.sh`.
  - 5-seed hyperparameter sweeps for PINN in-sample and forecasting experiments are performed in `{lorenz_pinn_insample.py, lorenz_pinn_insample_runscript.sh, lorenz_pinn_insample_driver_val.sh}` and `{lorenz_pinn_forecasting.py, lorenz_pinn_forecasting_runscript.sh, lorenz_pinn_forecasting_driver_val.sh}`, respectively. The best hyperparameter settings are selected via `pinn_cv_analyzer.ipynb`.
  - Full-seed runs using the selected PINN hyperparameters are performed via `{lorenz_pinn_insample_final.py, lorenz_pinn_insample_final_driver.sh}` and `{lorenz_pinn_forecasting_final.py, lorenz_pinn_forecasting_final_driver.sh}`.
  - The `logger.ipynb` summarizes all experiments' resultant metrics, with figures comparing MAGI vs. the DeepXDE PINN generated via `visualizer.ipynb`.

- **SEIR Experiments:** Within the `magi-vs-deepxde-pinn/seir` subdirectory, the corresponding experiments are executed using analogous files as above.

**License꞉** all assets in our paper and accompanying repository are under CC BY‑NC 4.0.

