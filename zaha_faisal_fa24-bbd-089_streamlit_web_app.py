"""Streamlit app: Customer Support Intent Classifier (Zaha Faisal, FA24-BBD-089)."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from zaha_faisal_fa24_bbd_089_text_preprocessing import clean_text

HERE = Path(__file__).parent
PREFIX = "zaha_faisal_fa24-bbd-089"
LOW_CONFIDENCE = 0.50

st.set_page_config(page_title="Customer Support Intent Classifier", page_icon="💬")


@st.cache_resource  # load once, no retraining
def load_files():
    return (joblib.load(HERE / f"{PREFIX}_trained_svm_model.pkl"),
            joblib.load(HERE / f"{PREFIX}_tfidf_vectorizer.pkl"))


def pretty(label):
    return label.replace("_", " ").title()


model, vectorizer = load_files()

st.title("💬 Customer Support Intent Classifier")
st.write("Type a customer message in English and the model predicts what the customer wants.")

EXAMPLES = ["I want to cancel my order", "How can I get my money back?",
            "I forgot my password", "Help me track my order"]


def use_example(text):
    st.session_state.message = text


st.caption("Try an example:")
for column, example in zip(st.columns(len(EXAMPLES)), EXAMPLES):
    column.button(example, on_click=use_example, args=(example,), width="stretch")

text = st.text_area("Customer message", key="message", height=110,
                    placeholder="e.g. I need to change my delivery address")

if st.button("Predict", type="primary"):
    cleaned = clean_text(text)
    if not cleaned:
        st.warning("Please enter a message that contains some English words.")
    else:
        probs = model.predict_proba(vectorizer.transform([cleaned]))[0]
        top = pd.Series(probs, index=model.classes_).sort_values(ascending=False).head(5)
        label, confidence = top.index[0], float(top.iloc[0])

        st.success(f"Predicted class: **{pretty(label)}**")
        st.metric("Confidence", f"{confidence:.1%}")
        st.progress(confidence)
        if confidence < LOW_CONFIDENCE:
            st.warning("Low confidence: the message may be unclear or outside the 27 supported intents.")

        st.subheader("Top 5 probabilities")
        table = pd.DataFrame({"Intent": [pretty(i) for i in top.index],
                              "Probability (%)": (top.values * 100).round(2)})
        st.dataframe(table, hide_index=True, width="stretch")
        st.bar_chart(table, x="Intent", y="Probability (%)", horizontal=True)
        with st.expander("Text after preprocessing"):
            st.code(cleaned)

with st.sidebar:
    st.header("About")
    st.write("NLP Semester Project\n\n**Zaha Faisal**\n\nFA24-BBD-089")
    st.write("Model: Linear SVM with TF-IDF (word and character n-grams)")
    with st.expander("All 27 supported intents"):
        st.write("\n".join(f"- {pretty(c)}" for c in model.classes_))
