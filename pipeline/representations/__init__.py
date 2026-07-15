"""Representation builders."""
from pipeline.representations.features_eeg_emg import extract_eeg_emg_features
from pipeline.representations.features_mu import extract_mu_proxy_features
from pipeline.representations.features_wavelet import extract_wavelet_multimodal_features
from pipeline.representations.scalogram import signal_to_scalogram
from pipeline.representations.sequences import pack_ecg_emg_sequence
from pipeline.representations.stft import SpectrogramDataset, signal_to_spectrogram

__all__ = [
    "SpectrogramDataset",
    "signal_to_spectrogram",
    "signal_to_scalogram",
    "extract_mu_proxy_features",
    "extract_wavelet_multimodal_features",
    "extract_eeg_emg_features",
    "pack_ecg_emg_sequence",
]
