# Speech Emotion Recognition (SER)

This project builds a Speech Emotion Recognition system using acoustic features
(MFCCs, chroma, spectral contrast, tonnetz, pitch) and an SVM classifier, with
a Streamlit frontend.

## Project Structure

- `dataset/` – Put your audio data here, one folder per emotion label.
- `src/` – Feature extraction, data prep, training, inference.
- `artifacts/` – Saved features, labels, model, and label encoder.
- `app/` – Streamlit UI.

## Setup

```bash
pip install -r requirements.txt
