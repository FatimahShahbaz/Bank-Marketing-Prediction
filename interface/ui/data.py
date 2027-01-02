"""Everything shown comes from the dataset, the saved model and the training results."""
import json, joblib, pandas as pd, streamlit as st
from features import ROOT, load, split

R, M = ROOT / "results", ROOT / "models"

@st.cache_data
def dataset():
    return load()

@st.cache_data
def results():
    return pd.read_csv(R / "all_models.csv")

@st.cache_data
def best_info():
    return json.loads((M / "best_model.json").read_text())

@st.cache_resource
def model():
    return joblib.load(M / "best_model.joblib")

@st.cache_data
def test_predictions():
    """{(model, stage): (probabilities, confusion matrix)} plus the true test labels."""
    out = {}
    for f in R.glob("*.pkl"):
        for row, extra in joblib.load(f):
            out[(row["model"], row["stage"])] = (extra["test"]["proba"], extra["test"]["cm"])
    return out, split()[5]
