import tempfile

import streamlit as st
import numpy as np
import pandas as pd

from pathlib import Path
import sys

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.infer import predict_emotion  


st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎧",
    layout="centered"
)

st.title("🎧 Speech Emotion Recognition")
st.write(
    "Upload a speech audio file and the model will predict the emotion "
    "based on acoustic features (pitch, timbre, MFCCs, etc.)."
)

uploaded_file = st.file_uploader(
    "Upload an audio file (.wav, .flac, .ogg, .mp3)",
    type=["wav", "flac", "ogg", "mp3"]
)

if uploaded_file is not None:
    # Show audio player
    st.audio(uploaded_file, format="audio/wav")

    if st.button("Analyze Emotion"):
        with st.spinner("Analyzing..."):
            # Save uploaded file to a temporary file for librosa
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            try:
                result = predict_emotion(tmp_path)

                pred_label = result["pred_label"]
                pred_proba = result["pred_proba"]
                proba_per_class = result["proba_per_class"]

                st.subheader("Predicted Emotion")
                st.markdown(
                    f"### **{pred_label.upper()}** "
                    f"({pred_proba * 100:.2f}% confidence)"
                )

                st.subheader("Class Probabilities")
                df = pd.DataFrame({
                    "Emotion": list(proba_per_class.keys()),
                    "Probability": list(proba_per_class.values())
                }).sort_values("Probability", ascending=False)

                st.bar_chart(df.set_index("Emotion"))

                with st.expander("Raw probability values"):
                    st.table(df.reset_index(drop=True))

            except Exception as e:
                st.error(f"Error during prediction: {e}")
