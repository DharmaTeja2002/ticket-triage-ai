"""
Streamlit Demo - Support Ticket Triage Tool
"""

import streamlit as st
import pandas as pd
from triage_engine import train_and_eval, TEST_SAMPLES

st.set_page_config(page_title="Ticket Triage", page_icon="🎫")

st.title("🎫 Ticket Triage System")
st.write("Predicts ticket category, confidence %, SLA priority, and flags <60% confidence for human review.")

@st.cache_resource
def get_model():
    return train_and_eval()

results = get_model()
model = results["model"]

st.sidebar.header("Model Performance")
st.sidebar.write(f"**Logistic Regression:** {results['acc_lr']*100:.1f}%")
st.sidebar.write(f"**Naive Bayes:** {results['acc_nb']*100:.1f}%")

preset = st.selectbox("Pick a sample ticket or enter custom text:", ["Custom Input"] + [f"Sample {i}: {t['subject']}" for i, t in enumerate(TEST_SAMPLES, 1)])

subj_init, body_init = "", ""
if preset != "Custom Input":
    idx = int(preset.split(":")[0].replace("Sample ", "")) - 1
    subj_init = TEST_SAMPLES[idx]["subject"]
    body_init = TEST_SAMPLES[idx]["body"]

subj = st.text_input("Subject", value=subj_init)
body = st.text_area("Body", value=body_init, height=120)

if st.button("Categorize Ticket") or (subj and body):
    res = model.predict_ticket(subj, body)
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted Category", res["category"])
    col2.metric("Confidence", f"{res['confidence']}%")
    col3.metric("Priority", res["priority"])

    if res["needs_human_review"]:
        st.warning("⚠️ Low confidence (<60%) - routed to manual review queue.")
    else:
        st.success(f"✅ Auto-routed to {res['category']} queue.")

    st.write("**Probabilities per class:**")
    st.dataframe(pd.DataFrame(list(res["probabilities"].items()), columns=["Category", "Probability (%)"]), hide_index=True)
