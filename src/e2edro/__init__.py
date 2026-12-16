"""Distributionally robust end-to-end (decision-focused) portfolio construction.

Re-engineered implementation of Costa & Iyengar (2023), *Distributionally robust end-to-end
portfolio construction*, Quantitative Finance 23(10), doi:10.1080/14697688.2023.2236148. The
code that accompanied the paper is release v1.0 of https://github.com/Iyengar-Lab/E2E-DRO.
"""

from e2edro.enums import LayerType, PerformanceLoss, PredictorType, RiskMeasure

__all__ = ["LayerType", "PerformanceLoss", "PredictorType", "RiskMeasure", "__version__"]

__version__ = "2.0.0"
