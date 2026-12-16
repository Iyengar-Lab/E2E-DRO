"""The five numerical experiments of Costa & Iyengar (2023) as experiment specs.

Systems follow the paper's Tables 3, 5, 7, 9 and 11 (initial values and learnable parameters).
Experiments 1-4 use the 20 stocks and 8 factors (dataset "paper"); Experiment 5 uses synthetic
data with linear and neural-network predictors. The framework follows the method as stated in
the paper and uses refreshed data, so results are comparable to, not identical with, the
published tables.
"""

from __future__ import annotations

from e2edro.backtest.rolling import RollingConfig
from e2edro.data.synthetic import SyntheticConfig
from e2edro.enums import LayerType, PredictorType
from e2edro.models.e2e import ModelConfig
from e2edro.runner import ExperimentSpec, SystemSpec
from e2edro.training.cv import CVConfig

SEED = 1000

EW = SystemSpec("EW")
PO = SystemSpec("PO", ModelConfig(LayerType.NOMINAL, learn_theta=False, learn_gamma=False))
BASE = SystemSpec("Base", ModelConfig(LayerType.BASE, learn_gamma=False, learn_delta=False))
NOMINAL = SystemSpec("Nominal", ModelConfig(LayerType.NOMINAL))
DR = SystemSpec("DR", ModelConfig(LayerType.HELLINGER))


def _dr(name: str, theta: bool, gamma: bool, delta: bool) -> SystemSpec:
    model = ModelConfig(
        LayerType.HELLINGER, learn_theta=theta, learn_gamma=gamma, learn_delta=delta
    )
    return SystemSpec(name, model)


def _nominal(name: str, theta: bool, gamma: bool) -> SystemSpec:
    return SystemSpec(name, ModelConfig(LayerType.NOMINAL, learn_theta=theta, learn_gamma=gamma))


def experiment_1() -> ExperimentSpec:
    """General evaluation: EW, PO, Base, Nominal and DR, each learning all its parameters."""
    return ExperimentSpec(
        "exp1_general",
        (EW, PO, BASE, NOMINAL, DR),
        description="Paper Experiment 1 (Table 3): holistic backtest.",
    )


def experiment_2() -> ExperimentSpec:
    """Learning delta: PO, DR with all parameters fixed, DR learning delta only."""
    return ExperimentSpec(
        "exp2_learn_delta",
        (PO, _dr("DR (fixed)", False, False, False), _dr("DR (learn delta)", False, False, True)),
        description="Paper Experiment 2 (Table 5): theta and gamma fixed.",
    )


def experiment_3() -> ExperimentSpec:
    """Learning gamma: PO, Nominal learning gamma, DR learning gamma (theta and delta fixed)."""
    return ExperimentSpec(
        "exp3_learn_gamma",
        (
            PO,
            _nominal("Nominal (learn gamma)", False, True),
            _dr("DR (learn gamma)", False, True, False),
        ),
        description="Paper Experiment 3 (Table 7): theta and delta fixed.",
    )


def experiment_4() -> ExperimentSpec:
    """Learning theta: PO, Base, Nominal and DR learning theta only (gamma and delta fixed)."""
    return ExperimentSpec(
        "exp4_learn_theta",
        (
            PO,
            BASE,
            _nominal("Nominal (learn theta)", True, False),
            _dr("DR (learn theta)", True, False, False),
        ),
        description="Paper Experiment 4 (Table 9): gamma and delta fixed.",
    )


def experiment_5() -> ExperimentSpec:
    """Synthetic data: nominal vs DR with linear, two- and three-hidden-layer predictors.

    Settings of the original code for this experiment: T = 100 past errors, 70/30 train/test
    split, one validation fold (80/20 of the training rows), epochs in {20, 40, 60}, one test
    window, and one seed per predictor pair so that both systems of a pair start from the same
    weights. Predictors keep their random initial weights (no OLS start), as the paper states.
    """
    systems = []
    for predictor, seed in (
        (PredictorType.LINEAR, 2000),
        (PredictorType.MLP2, 3000),
        (PredictorType.MLP3, 4000),
    ):
        for layer, label in ((LayerType.NOMINAL, "Nominal"), (LayerType.HELLINGER, "DR")):
            model = ModelConfig(layer, predictor=predictor, n_obs=100, ols_init=False, seed=seed)
            systems.append(SystemSpec(f"{label} ({predictor.value})", model))
    return ExperimentSpec(
        "exp5_synthetic",
        tuple(systems),
        dataset="synthetic",
        synthetic=SyntheticConfig(),
        cv=CVConfig(epochs=(20, 40, 60), n_folds=1),
        rolling=RollingConfig(train_size=0.7, n_rolls=1),
        description="Paper Experiment 5 (Table 11): robustness with complex prediction layers.",
    )


EXPERIMENTS = {1: experiment_1, 2: experiment_2, 3: experiment_3, 4: experiment_4, 5: experiment_5}


def experiment(number: int) -> ExperimentSpec:
    """Experiment spec by its number in the paper (1-5)."""
    try:
        return EXPERIMENTS[number]()
    except KeyError as exc:
        raise KeyError(f"Unknown experiment {number}; choose from {sorted(EXPERIMENTS)}.") from exc
