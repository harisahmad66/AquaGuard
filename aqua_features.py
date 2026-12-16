"""Helper classes for the AquaGuard Lahore arsenic project.

They live in their own file (not inside the main script) so that the trained model can be loaded
later by the web app (Stage 3). Keep this file in the SAME folder as the scripts and the app.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# Milligrams per milli-equivalent (atomic/molecular weight divided by charge).
EQ_WEIGHT = {"Ca": 20.04, "Mg": 12.15, "Na": 22.99, "K": 39.10,
             "HCO3": 61.02, "SO4": 48.03, "Cl": 35.45, "NO3": 62.00}
CATIONS = ["Ca", "Mg", "Na", "K"]
ANIONS = ["HCO3", "SO4", "Cl", "NO3"]

# Hydrochemical ratios used in groundwater studies as indicators of the chemical regime
# (sodium dominance / ion exchange, alkalinity dominance, sulfate relative to chloride, Ca:Mg).
HYDRO_NAMES = ["Na_K_frac", "HCO3_frac", "SO4_Cl", "Ca_Mg"]


def _meq(df):
    return {k: df[k] / EQ_WEIGHT[k] for k in EQ_WEIGHT}


def charge_balance_error(df):
    """Percent charge-balance error (cations - anions)/(cations + anions) x 100.
    Close to 0 for a complete, accurate analysis. Large values mean ions are missing or mis-measured."""
    m = _meq(df)
    cat = sum(m[k] for k in CATIONS)
    an = sum(m[k] for k in ANIONS)
    return (cat - an) / (cat + an) * 100


class HydroFeatures(BaseEstimator, TransformerMixin):
    """Optionally appends hydrochemical ratios computed from the raw ion concentrations (mg/L)."""

    def __init__(self, enabled=True):
        self.enabled = enabled

    def fit(self, X, y=None):
        self.columns_ = list(X.columns) if isinstance(X, pd.DataFrame) else None
        return self

    def transform(self, X):
        X = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.columns_)
        if not self.enabled:
            return X
        m = _meq(X)
        cat = sum(m[k] for k in CATIONS)
        an = sum(m[k] for k in ANIONS)
        X["Na_K_frac"] = (m["Na"] + m["K"]) / cat
        X["HCO3_frac"] = m["HCO3"] / an
        X["SO4_Cl"] = m["SO4"] / m["Cl"]
        X["Ca_Mg"] = m["Ca"] / m["Mg"]
        return X.replace([np.inf, -np.inf], np.nan)


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clips every column to its [low, high] quantiles learned on the TRAINING data only."""

    def __init__(self, low=0.01, high=0.99):
        self.low = low
        self.high = high

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.low, axis=0)
        self.hi_ = np.nanquantile(X, self.high, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


def target_transformer(kind="raw"):
    """Transformation applied to arsenic before fitting (undone automatically for predictions).
    'raw' = standardise only. 'log' = log(1+x) then standardise."""
    if kind == "log":
        return Pipeline([("log", FunctionTransformer(np.log1p, inverse_func=np.expm1, validate=False)),
                         ("sc", StandardScaler())])
    return StandardScaler()
