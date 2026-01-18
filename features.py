import numpy as np
import librosa


def extract_features(
    file_path: str,
    target_sr: int = 16000,
    n_mfcc: int = 20
) -> np.ndarray:
    """
    Extract acoustic features from an audio file:
    - MFCC (mean, std)
    - Chroma STFT (mean, std)
    - Mel-spectrogram (mean, std)
    - Spectral contrast (mean, std)
    - Tonnetz (mean, std)
    - Pitch (f0) from YIN (mean, std)

    Returns:
        1D numpy array of concatenated features.
    """
    y, sr = librosa.load(file_path, sr=target_sr, mono=True)
    if y.size == 0:
        raise ValueError(f"Empty audio file: {file_path}")

    y, _ = librosa.effects.trim(y)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    stft = np.abs(librosa.stft(y))
    chroma = librosa.feature.chroma_stft(S=stft, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)
    chroma_std = np.std(chroma, axis=1)

    mel = librosa.feature.melspectrogram(y=y, sr=sr)
    mel_db = librosa.power_to_db(mel)
    mel_mean = np.mean(mel_db, axis=1)
    mel_std = np.std(mel_db, axis=1)

    contrast = librosa.feature.spectral_contrast(S=stft, sr=sr)
    contrast_mean = np.mean(contrast, axis=1)
    contrast_std = np.std(contrast, axis=1)

    y_harmonic = librosa.effects.harmonic(y)
    tonnetz = librosa.feature.tonnetz(y=y_harmonic, sr=sr)
    tonnetz_mean = np.mean(tonnetz, axis=1)
    tonnetz_std = np.std(tonnetz, axis=1)

    # Pitch (f0) using YIN
    f0 = librosa.yin(
        y,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr
    )
    # Remove unvoiced (nan) frames
    f0 = f0[~np.isnan(f0)]
    if f0.size > 0:
        f0_mean = np.mean(f0)
        f0_std = np.std(f0)
    else:
        f0_mean = 0.0
        f0_std = 0.0

    # Concatenate all features
    features = np.hstack([
        mfcc_mean, mfcc_std,
        chroma_mean, chroma_std,
        mel_mean, mel_std,
        contrast_mean, contrast_std,
        tonnetz_mean, tonnetz_std,
        np.array([f0_mean, f0_std])
    ])

    return features
