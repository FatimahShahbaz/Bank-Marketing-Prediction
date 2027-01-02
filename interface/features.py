"""Loading, splitting and preprocessing. Everything learned is fitted on training data only."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()

def load():
    return pd.read_csv(ROOT / "data" / "bank-full.csv", sep=";")

def split():
    d = load()
    X, y = d.drop(columns=["y", "duration"]), (d.y == "yes").astype(int)
    Xtr, Xt, ytr, yt = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
    Xva, Xte, yva, yte = train_test_split(Xt, yt, test_size=0.50, stratify=yt, random_state=42)
    return Xtr, Xva, Xte, ytr, yva, yte

class Engineer(BaseEstimator, TransformerMixin):
    def __init__(self, engineer=True):
        self.engineer = engineer
    def fit(self, X, y=None):
        self.fitted_ = True
        return self
    def transform(self, X):
        X = X.copy()
        month = X.month.map({m: i + 1 for i, m in enumerate(MONTHS)})
        if not self.engineer:
            X["month"] = month
            return X
        X["was_previously_contacted"] = (X.pdays != -1).astype(int)
        X["pdays"] = X.pdays.clip(lower=0)
        X["balance_is_negative"] = (X.balance < 0).astype(int)
        X["balance_log"] = np.sign(X.balance) * np.log1p(X.balance.abs())
        for name, v, period in (("month", month, 12), ("day", X.day, 31)):
            X[name + "_sin"] = np.sin(2 * np.pi * v / period)
            X[name + "_cos"] = np.cos(2 * np.pi * v / period)
        X["previous_ratio"] = X.previous / (X.previous + X.campaign)
        X["age_group"] = pd.cut(X.age, [0, 29, 39, 49, 59, 200],
                                labels=["18-29", "30-39", "40-49", "50-59", "60+"]).astype(str)
        return X.drop(columns=["month"])

def preprocessor(engineer=True):
    cats = make_column_selector(dtype_exclude="number")
    nums = make_column_selector(dtype_include="number")
    return [("engineer", Engineer(engineer)),
            ("columns", ColumnTransformer([
                ("num", StandardScaler(), nums),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats)]))]

def pipeline(model, engineer=True):
    return Pipeline(preprocessor(engineer) + [("model", model)])
