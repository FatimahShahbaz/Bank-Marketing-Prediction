import streamlit as st
from ui import views
from ui.components import style

st.set_page_config(page_title="Bank Marketing Prediction", page_icon="🏦", layout="wide")
style()
st.navigation([
    st.Page(views.home, title="Home", default=True),
    st.Page(views.analysis, title="Data analysis", url_path="data"),
    st.Page(views.performance, title="Model performance", url_path="performance"),
    st.Page(views.predict, title="Customer prediction", url_path="predict"),
    st.Page(views.about, title="About", url_path="about"),
]).run()
