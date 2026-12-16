# Distributionally Robust End-to-End Portfolio Construction

This repository contains the source code for our paper [Distributionally Robust End-to-End Portfolio Construction](https://doi.org/10.1080/14697688.2023.2236148), published in *Quantitative Finance* 23(10), 2023. Our paper introduces a robust end-to-end (E2E) learning system where the final decision layer is based on a distributionally robust (DR) optimization model for portfolio construction. This repository was created by [Giorgio Costa](https://gcosta151.github.io) and [Garud Iyengar](http://www.columbia.edu/~gi10/), and belongs to Iyengar Lab in the IEOR Department at Columbia University.

Version 2.0 is a re-engineered implementation of the same method: a modular package that is much faster on a desktop CPU and computes exact gradients through the decision layers. The code used to produce the results in the paper is tagged [v1.0](https://github.com/Iyengar-Lab/E2E-DRO/tree/v1.0). See the [changelog](#changelog) for what changed and why.

# Introduction
We propose an end-to-end distributionally robust system for portfolio construction that integrates the asset return prediction model with a distributionally robust portfolio optimization model. We also show how to learn the risk-tolerance parameter and the degree of robustness directly from data. End-to-end systems have an advantage in that information can be communicated between the prediction and decision layers during training, allowing the parameters to be trained for the final task rather than solely for predictive performance. However, existing end-to-end systems are not able to quantify and correct for the impact of model risk on the decision layer. Our proposed distributionally robust end-to-end portfolio selection system explicitly accounts for the impact of model risk. The decision layer chooses portfolios by solving a minimax problem where the distribution of the asset returns is assumed to belong to an ambiguity set centered around a nominal distribution. Using convex duality, we recast the minimax problem in a form that allows for efficient training of the end-to-end system.

In more recent literature, end-to-end systems of this kind are also known as decision-focused learning (DFL).

A copy of our paper is available in arXiv: [https://arxiv.org/abs/2206.05134](https://arxiv.org/pdf/2206.05134.pdf)

# Dependencies
- Python 3.13, managed with [uv](https://docs.astral.sh/uv/)
- PyTorch 2.x (CPU)
- cvxpy 1.x with the Clarabel solver
- cvxpylayers 1.x
- numpy/pandas/pyarrow/matplotlib/joblib/requests

All versions are pinned in `uv.lock`. Asset prices are downloaded from [Tiingo](https://www.tiingo.com), which needs a free API token, and factor returns from [Kenneth French's data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).

# Usage
Clone the repository and create the environment:

```bash
uv sync
```

To download the data, add your Tiingo token to a `.env` file at the root of the repository (it is git-ignored), or set it as an environment variable:

```
TIINGO_API_KEY=<your token>
```

The first run downloads the prices of the paper's 20 stocks and the 8 Fama-French factors, and caches them as parquet files in `data/`. Later runs read the cache.

To reproduce the experimental results, use `experiments/run_paper.py`:

```bash
uv run python experiments/run_paper.py 1 --n-jobs 8              # Experiment 1 with 8 processes
uv run python experiments/run_paper.py 1 2 3 4 5 --n-jobs 8      # all five experiments
uv run python experiments/run_paper.py 1 --smoke --n-jobs 4      # quick check of the pipeline
```

Each run is saved in its own folder named by its start time, e.g. `results/experiments/exp1_general/2026-12-15_113942/`. It holds the portfolio weights, returns, learned parameters, training histories and cross-validation losses of every system, and a `report/` folder with the paper's tables and figures (summary statistics, cross-validation losses, selected hyperparameters, wealth evolution, cumulative Sharpe ratio, learned γ and δ) together with timing tables. An interrupted run can be continued with `--resume <run folder name>`.

The same experiments can be run from Python:

```python
from e2edro.paper import experiment
from e2edro.runner import new_run_id, run_experiment

result = run_experiment(experiment(1), n_jobs=8, run=new_run_id())
result.summary  # return, volatility, Sharpe ratio, IHHI, max drawdown, turnover
result.wealth()  # wealth paths of all systems
```

Anyone wishing to design their own robust portfolios should refer to the e2edro package in `src/e2edro`. It contains the following modules:
- models/e2e.py: Allows one to construct DR E2E models. A model combines a prediction layer, a decision layer, and the learnable risk-tolerance (γ) and robustness (δ) parameters.
- models/predictors.py: Includes the prediction layers: a linear model initialized by ordinary least squares, and feedforward neural networks with two or three hidden layers.
- models/risk.py: Includes two alternative deviation risk functions: the portfolio variance and the portfolio mean absolute deviation.
- layers/: Includes the differentiable decision layers: the base, nominal, Hellinger and total variation models. New layers can be added through a registry.
- training/losses.py: Includes three alternative task losses for end-to-end learning: the portfolio return, the portfolio Sharpe ratio, and the portfolio single-period return over the portfolio multi-period standard deviation, each with an optional prediction-error term.
- training/trainer.py and training/cv.py: The training algorithm of the paper and the time-series cross-validation of the learning rate and number of epochs.
- backtest/: The rolling out-of-sample test with periodic retraining, and the equal-weight benchmark.
- data/: Provides code to download asset prices from Tiingo and factor data from Kenneth French's data library, and to generate the synthetic data of Experiment 5.
- paper.py, runner.py and report.py: The paper's five experiments, the code that runs them and saves their results, and the code that writes their tables and figures.

The test suite runs with `uv run pytest`. Tests that need the real data are skipped when the data cannot be downloaded.

# Changelog

## v2.0 (December 2026)
A complete re-engineering of the code base. The method is the one described in the paper; the implementation, speed and accuracy are new.

**Code structure**
- The single `e2edro.py` module and the `main.py` script are replaced by a package with separate modules for the optimization layers, models, training, backtesting, data, experiments and reporting. Each experiment of the paper is a declarative specification in `paper.py`.
- The code is fully type-annotated and checked with ruff and mypy, and comes with a test suite (pytest) covering the layers, their gradients, training, backtesting and data handling.
- The environment is managed with uv, with every dependency pinned in `uv.lock`.

**Speed.** Experiment 1 (five systems, including cross-validation of every learnable system) now completes in about 4 minutes on an 8-core desktop CPU. Training the DR system costs about 1 ms per decision date and epoch on one CPU core, against roughly 35 to 95 ms in v1.0. The main changes:
- The prediction layer and the windows of past prediction errors are computed once per batch by indexing, instead of one date at a time.
- All decision dates of an epoch are solved in one batched call.
- Cross-validation trains each learning rate once per fold and records the validation loss at every candidate number of epochs along the way, which gives the same results as training each pair from scratch.
- Cross-validation folds and the rolling test windows run in parallel processes.
- The nominal layer is solved as a small quadratic program by an exact active-set method.
- The Hellinger DR layer is solved by a batched interior-point method written for this problem (a primal-dual log-barrier method with damped Newton steps), with Clarabel as a fallback. On the paper's data, for the values of δ learned in Experiment 1, it is 4 to 6 times faster than Clarabel per problem and reaches the exact optimum.

**Accuracy**
- Gradients through the nominal, Hellinger and total variation layers are computed exactly by implicit differentiation of their optimality conditions. v1.0 used generic conic differentiation, whose gradients could be off by tens of percent for the robust layers.
- The robust layers are solved in rescaled units (prediction errors with unit root-mean-square), which improves the numerical accuracy of the solver.
- Samples that cannot be solved or differentiated reliably are detected, solved again by a generic solver and logged, so no invalid value reaches training.

**Method, aligned with the paper**
- The prediction-error term of the task loss uses the weight stated in the paper (0.5); v1.0 divided it by the number of assets.
- The look-ahead window of the task loss is 13 weeks, as stated in the paper; v1.0 used 14.
- The synthetic data of Experiment 5 follow the process described in the paper; the details the paper leaves open are documented in `data/synthetic.py`.

**Training safeguards**
- δ is now also bounded above during training, at 0.95 δ_max, where δ_max is the largest possible distance from the nominal distribution; at δ_max the ambiguity set contains every distribution. Set `delta_cap=None` in the model configuration to leave δ unbounded above, as in the paper.
- A warning is logged whenever γ or δ reaches one of its bounds.

**Data**
- Asset prices now come from Tiingo (adjusted closes) instead of AlphaVantage, for the same 20 stocks and dates. Factor returns still come from Kenneth French's data library. The weekly returns match the v1.0 data for 18 of the 20 stocks and agree within 0.1 basis points for VZ; AMZN differs in two weeks of March 2000, where the v1.0 data contain a stale price.
- Data are downloaded on first use and cached locally as parquet files; they are no longer stored in the repository.
- Because the data and solvers differ, results are close to, but not identical with, the tables in the paper.

**Experiments and reporting**
- Every run is saved in its own timestamped folder with all results, a log and the run's settings, and can be resumed.
- The tables and figures of the paper are written automatically for every experiment, along with a profile of where the run time was spent.

**Removed**
- The `cache/` folder (downloaded data, trained models and figures), `main.py` and the editor project files. They remain available under the v1.0 tag.

## v1.0 (April 2023)
The code used to produce the results in the paper.

# Licensing
Unless otherwise stated, the source code is copyright of Columbia University and licensed under the Apache 2.0 License.
