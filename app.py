"""Streamlit app: paste an SMS message and see if it looks like spam.

Usage: streamlit run app.py
"""

import streamlit as st

from spam_filter import build_model, load_messages


@st.cache_resource(show_spinner="Training the model (a few seconds, first run only)...")
def get_model():
    return build_model().fit(*load_messages())


st.set_page_config(page_title="SMS spam classifier", page_icon="📩")
st.title("SMS spam classifier")
st.write("Paste a text message to see if it looks like spam. The model was trained on English messages.")

message = st.text_area("Message", placeholder="Congratulations! You have won a prize. Call now...")

if st.button("Check message", type="primary"):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        probability = get_model().predict_proba([message])[0, 1]
        if probability >= 0.5:
            st.error(f"🚫 Looks like spam (model score {probability:.0%})")
        else:
            st.success(f"✅ Looks fine (model score {probability:.0%})")
        st.caption("The filter makes mistakes. Do not open links from people you do not know.")
