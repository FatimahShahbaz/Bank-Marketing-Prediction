import pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from sklearn.metrics import roc_curve
from features import MONTHS, ROOT
from ui.data import dataset, results, best_info, model, test_predictions
from ui.components import banner, metrics, chart, result_card, NAVY, TEAL, GREY

def home():
    d, info = dataset(), best_info()
    yes = (d.y == "yes").mean()
    banner("Bank Marketing Prediction",
           "Predicts, before the phone call, whether a bank customer will subscribe to a term deposit.")
    metrics([("Total records", f"{len(d):,}"), ("Input features", d.shape[1] - 1),
             ("Target variable", "y"), ("Classification type", "Binary")])
    st.subheader("Dataset at a glance")
    metrics([("Subscribed", f"{yes:.1%}"), ("Median age", f"{d.age.median():.0f}"),
             ("Median balance", f"€{d.balance.median():,.0f}"),
             ("Had a housing loan", f"{(d.housing == 'yes').mean():.1%}")])
    st.info(f"Final model: **{info['model']}**. The model uses 15 features; call duration is left out "
            "because it is not known before the call.")

def analysis():
    d = dataset()
    banner("Data analysis", "The raw data before any preprocessing.")
    metrics([("Rows", f"{len(d):,}"), ("Columns", d.shape[1]),
             ("Missing values", int(d.isna().sum().sum())), ("Duplicate records", int(d.duplicated().sum()))])
    overview, features, charts = st.tabs(["Preview", "Features and quality", "Charts"])
    with overview:
        st.dataframe(d.head(50), hide_index=True, width="stretch")
    with features:
        num = d.select_dtypes("number").columns
        st.markdown(f"**Numerical:** {', '.join(num)}")
        st.markdown(f"**Categorical:** {', '.join(c for c in d if c not in num)}")
        st.dataframe(pd.DataFrame({"feature": d.columns, "missing": d.isna().sum().values,
            "'unknown' values": [(d[c] == "unknown").sum() for c in d]}), hide_index=True, width="stretch")
    with charts:
        a, b = st.columns(2)
        counts = d.y.value_counts()
        with a:
            chart(px.pie(names=counts.index, values=counts.values, hole=.6, title="Target classes",
                         color=counts.index, color_discrete_map={"no": NAVY, "yes": TEAL}))
        with b:
            chart(px.histogram(d, x="age", nbins=40, title="Age", color_discrete_sequence=[NAVY]))
        for col, name in zip(st.columns(2), ["job", "education"]):
            v = d[name].value_counts().sort_values()
            with col:
                chart(px.bar(x=v.values, y=v.index, orientation="h", title=name.title(),
                             labels={"x": "customers", "y": ""}, color_discrete_sequence=[TEAL]))
        low, high = d.balance.quantile([.01, .99])
        chart(px.histogram(d[d.balance.between(low, high)], x="balance", nbins=60,
                           title="Account balance in euros (middle 98%)", color_discrete_sequence=[NAVY]))

def performance():
    r, info = results(), best_info()
    r["name"] = r.model + " (" + r.stage + ")"
    best = r[(r.model == info["model"]) & (r.stage == info["stage"])].iloc[0]
    banner("Model performance", "Test-set results for every trained model.")
    st.subheader(f"Final model: {best['name']}")
    metrics([("Accuracy", f"{best.test_acc:.1%}"), ("Precision (yes)", f"{best.test_p_yes:.1%}"),
             ("Recall (yes)", f"{best.test_r_yes:.1%}"), ("F1 (yes)", f"{best.test_f1_yes:.1%}"),
             ("ROC-AUC", f"{best.test_auc:.3f}")])
    st.caption("Chosen on validation data by a score combining Macro F1, ROC-AUC, recall and overfitting. "
               "It is not the most accurate model: it was chosen to find more subscribers.")
    cols = {"name": "Model", "test_acc": "Accuracy", "test_p_yes": "Precision",
            "test_r_yes": "Recall", "test_f1_yes": "F1", "score": "Selection score"}
    t = r[list(cols)].rename(columns=cols)
    st.dataframe(t.style.format("{:.3f}", subset=t.columns[1:])
                 .apply(lambda row: ["background-color:#CCFBF1" if row.Model == best["name"] else ""] * len(row), axis=1),
                 hide_index=True, width="stretch", height=(len(t) + 1) * 35 + 3)
    st.caption("Precision, recall and F1 are for the 'yes' class. The highlighted row is the final model.")
    pick = st.selectbox("Compare models by", list(cols.values())[1:], index=4)
    t = t.sort_values(pick)
    fig = px.bar(t, x=pick, y="Model", orientation="h", title=f"{pick} by model")
    fig.update_traces(marker_color=[TEAL if m == best["name"] else GREY for m in t.Model])
    chart(fig, 520)
    preds, y = test_predictions()
    key = (info["model"], info["stage"])
    a, b = st.columns(2)
    with a:
        chart(px.imshow(preds[key][1], text_auto=True, color_continuous_scale="Teal",
                        x=["Predicted no", "Predicted yes"], y=["Actual no", "Actual yes"],
                        title="Confusion matrix, final model").update_coloraxes(showscale=False), 420)
    with b:
        fig = go.Figure()
        for k, (p, _) in sorted(preds.items(), key=lambda kv: kv[0] == key):
            f, tpr, _ = roc_curve(y, p)
            fig.add_scatter(x=f, y=tpr, mode="lines", name=" ".join(k), showlegend=k == key,
                            line=dict(color=TEAL if k == key else "#CBD5E1", width=3 if k == key else 1))
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", showlegend=False, line=dict(dash="dash", color=GREY))
        fig.update_layout(title="ROC curves (final model in teal)", xaxis_title="False positive rate",
                          yaxis_title="True positive rate", legend=dict(x=.3, y=.05))
        chart(fig, 420)

def predict():
    banner("Customer prediction", "Enter one customer, or upload a file of new customers.")
    one, many = st.tabs(["Single customer", "Upload CSV"])
    with one:
        single()
    with many:
        batch()

NEEDED = ["age", "job", "marital", "education", "default", "balance", "housing", "loan", "contact",
          "day", "month", "campaign", "pdays", "previous", "poutcome"]

def batch():
    st.write("Required columns: " + ", ".join(NEEDED) + ". An optional y column (yes/no) is used to check the predictions.")
    sample = ROOT / "sample_unseen.csv"
    st.download_button("Download sample unseen data", sample.read_bytes(), "sample_unseen.csv", "text/csv")
    file = st.file_uploader("CSV file", type="csv")
    if file is None:
        return
    try:
        df = pd.read_csv(file, sep=None, engine="python")
        missing = [c for c in NEEDED if c not in df.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
            return
        X = df[NEEDED].copy()
        X["month"] = X.month.str.lower()
        if X.isna().any().any() or not X.month.isin(MONTHS).all():
            st.error("The file has empty cells or invalid month names (use jan, feb and so on).")
            return
        p = model().predict_proba(X)[:, 1]
    except Exception as e:
        st.error(f"Could not read this file: {e}")
        return
    pred = pd.Series(p >= 0.5, index=df.index).map({True: "yes", False: "no"})
    items = [("Customers", len(df)), ("Predicted yes", int((pred == "yes").sum()))]
    if "y" in df:
        actual = df.y.astype(str).str.lower()
        hits = int(((pred == "yes") & (actual == "yes")).sum())
        items += [("Accuracy", f"{(pred == actual).mean():.1%}"),
                  ("Subscribers found", f"{hits} of {int((actual == 'yes').sum())}")]
    metrics(items)
    out = df.assign(prediction=pred, probability_yes=p.round(3))
    st.dataframe(out, hide_index=True, width="stretch")
    st.download_button("Download predictions", out.to_csv(index=False), "predictions.csv", "text/csv")

def single():
    st.subheader("Customer")
    a, b, c = st.columns(3)
    pick = lambda col, label, options, **k: col.selectbox(label, options, **k)
    row = dict(
        age=a.number_input("Age", 18, 100, 40),
        job=pick(b, "Job", sorted(dataset().job.unique())),
        marital=pick(c, "Marital status", ["married", "single", "divorced"]),
        education=pick(a, "Education", ["primary", "secondary", "tertiary", "unknown"]),
        default=pick(b, "Credit default", ["no", "yes"]),
        balance=c.number_input("Account balance (EUR)", -10000, 200000, 1000, step=100),
        housing=pick(a, "Housing loan", ["no", "yes"]),
        loan=pick(b, "Personal loan", ["no", "yes"]))
    st.subheader("This campaign")
    a, b, c, d = st.columns(4)
    row.update(contact=pick(a, "Contact method", ["cellular", "telephone", "unknown"]),
               day=b.number_input("Contact day", 1, 31, 15),
               month=pick(c, "Contact month", MONTHS, index=4),
               campaign=d.number_input("Campaign contacts", 1, 100, 1, help="Including this call"))
    st.subheader("Previous campaigns")
    before = st.toggle("This customer was contacted before")
    a, b, c = st.columns(3)
    days = a.number_input("Days since previous contact", 0, 1000, 90, disabled=not before)
    count = b.number_input("Previous contacts", 1, 300, 1, disabled=not before)
    outcome = pick(c, "Previous outcome", ["success", "failure", "other", "unknown"], disabled=not before)
    row.update(pdays=days if before else -1, previous=count if before else 0,
               poutcome=outcome if before else "unknown")
    if st.button("Predict", type="primary", width="stretch"):
        result_card(float(model().predict_proba(pd.DataFrame([row]))[0, 1]))
        st.caption("Class weighting raises this probability, so read it as a ranking score, "
                   "not an exact chance of subscribing.")

def about():
    banner("About this project", "A Machine Learning course project on bank telemarketing.")
    a, b = st.columns(2)
    a.subheader("Objectives")
    a.markdown("- Predict term deposit subscription before the call\n- Handle class imbalance\n"
               "- Compare single models and ensembles\n- Avoid data leakage")
    a.subheader("Dataset")
    a.markdown("[UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), ID 222, "
               "CC BY 4.0. Moro, Cortez and Rita (2014).")
    b.subheader("Algorithms")
    b.markdown("\n".join(f"- {m}" for m in results().model.unique()))
    b.subheader("Technologies")
    b.markdown("Python, pandas, scikit-learn, Streamlit, Plotly, joblib")
