"""Streamlit demo for the mental-health sentiment analysis project.

Run from this folder:

    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.analyze import analyze  # noqa: E402

EXAMPLES = {
    "Calm day": "I had a calm day and enjoyed lunch with a friend.",
    "Racing heart": "My heart is racing and I cannot stop worrying about everything.",
    "Empty and tired": "I have felt empty and tired for weeks, and nothing feels worth doing.",
    "Burned out": "Work has been overwhelming and I feel completely burned out.",
}

st.set_page_config(page_title="Mental health sentiment demo", layout="centered")
st.title("Mental health sentiment demo")
st.write(
    "Type a short statement. VADER scores the emotional tone. A linear SVM, "
    "trained on 42,144 labelled posts, picks the closest of seven categories. "
    "The two often disagree, because VADER only reads word tone."
)

if "statement" not in st.session_state:
    st.session_state.statement = ""


def load_example(text: str) -> None:
    st.session_state.statement = text


example_cols = st.columns(4)
for column, (label, text) in zip(example_cols, EXAMPLES.items()):
    column.button(label, on_click=load_example, args=(text,), use_container_width=True)

st.text_area("Statement", key="statement", height=150)
analyze_clicked = st.button("Analyze", type="primary")

if analyze_clicked:
    statement = st.session_state.statement.strip()
    if not statement:
        st.warning("Enter a statement first.")
    else:
        result = analyze(statement)
        tone_col, status_col = st.columns(2)

        with tone_col:
            st.subheader("Emotional tone")
            st.caption("VADER, scored on the original wording")
            st.metric("Sentiment", result["sentiment"])
            st.write(f"Compound score **{result['compound']:.3f}** (from −1 to +1)")
            tone = pd.DataFrame(
                {
                    "share": [
                        result["positive"],
                        result["neutral"],
                        result["negative"],
                    ]
                },
                index=["Positive", "Neutral", "Negative"],
            )
            st.bar_chart(tone, horizontal=True)

        with status_col:
            st.subheader("Closest category")
            st.caption("Linear SVM on cleaned text. A higher score is closer to that label.")
            st.metric("Category", result["status"])
            ranking = pd.DataFrame(result["ranking"])
            closeness = ranking["score"] - ranking["score"].min()
            st.bar_chart(
                pd.DataFrame({"closeness": closeness.to_numpy()}, index=ranking["label"]),
                horizontal=True,
            )
            st.caption("Longer bars are closer. The numbers below are the model's raw scores.")
            st.dataframe(ranking, hide_index=True, use_container_width=True)

        with st.expander("Cleaned text used by the SVM"):
            st.write(result["cleaned"] or "(no words left after cleaning)")

st.caption(
    "This is a class project demo, not a diagnosis. Labels come from public "
    "online posts, not from a clinician. If you are in crisis, call or text 988."
)
