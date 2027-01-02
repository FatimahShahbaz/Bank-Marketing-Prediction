import streamlit as st

NAVY, TEAL, GREY = "#0B2545", "#0F766E", "#94A3B8"

def style():
    st.markdown(f"""<style>
    .block-container {{max-width:1100px; padding-top:4rem;}}
    [data-testid="stSidebar"] {{background:{NAVY};}}
    [data-testid="stSidebar"] * {{color:#fff;}}
    [data-testid="stMetric"] {{border:1px solid #E2E8F0; border-top:3px solid {TEAL};
        border-radius:6px; padding:14px 16px;}}
    .banner {{background:{NAVY}; color:#fff; border-radius:10px; padding:28px 32px; margin-bottom:20px;}}
    .banner h1 {{color:#fff; margin:0; padding:0; font-size:2rem;}}
    .banner p {{margin:8px 0 0; color:#CBD5E1; max-width:65ch;}}
    .result {{border-radius:10px; padding:22px 26px; border-left:8px solid; margin:12px 0;}}
    .result h3 {{margin:0; padding:0;}}
    .track {{background:#E2E8F0; border-radius:6px; height:12px; margin:14px 0 6px;}}
    .fill {{height:12px; border-radius:6px;}}
    </style>""", unsafe_allow_html=True)

def banner(title, text):
    st.markdown(f'<div class="banner"><h1>{title}</h1><p>{text}</p></div>', unsafe_allow_html=True)

def metrics(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value)

def chart(fig, height=320):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10),
                      font_color=NAVY, legend_title_text="")
    st.plotly_chart(fig, width="stretch")

def result_card(p):
    yes = p >= 0.5
    color, bg = (TEAL, "#ECFDF5") if yes else ("#B45309", "#FFFBEB")
    text = "Likely to subscribe" if yes else "Unlikely to subscribe"
    st.markdown(f"""<div class="result" style="border-color:{color}; background:{bg}">
    <h3>{text} to a term deposit</h3>
    <div class="track"><div class="fill" style="width:{p*100:.1f}%; background:{color}"></div></div>
    Model probability of "yes": <b>{p:.1%}</b> (decision threshold 50%)</div>""", unsafe_allow_html=True)
