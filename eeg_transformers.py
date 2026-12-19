"""Custom Scikit-Learn transformers for end-to-end EEG Motor Imagery inference."""

import mne
import numpy as np
from mne.decoding import CSP
from sklearn.base import BaseEstimator, TransformerMixin


class MotorChannelSelector(BaseEstimator, TransformerMixin):
    """Validates shape/finiteness and slices 64ch EEGBCI input down to motor-strip channels.

    Input shape:  (n_trials, 64, n_time_samples) in Volts
    Output shape: (n_trials, len(channel_indices), n_time_samples)
    """

    def __init__(self, channel_indices, n_input_channels=64, expected_n_times=641):
        self.channel_indices = channel_indices
        self.n_input_channels = n_input_channels
        self.expected_n_times = expected_n_times

    def fit(self, X, y=None):
        self._validate(X)
        return self

    def transform(self, X):
        X_arr = self._validate(X)
        return np.ascontiguousarray(X_arr[:, list(self.channel_indices), :])

    def _validate(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 3:
            raise ValueError(f"Expected 3D array (n_trials, {self.n_input_channels}, {self.expected_n_times}), got shape {X_arr.shape}")
        if X_arr.shape[1] != self.n_input_channels:
            raise ValueError(f"Expected {self.n_input_channels} channels on axis 1, got {X_arr.shape[1]}")
        if X_arr.shape[2] != self.expected_n_times:
            raise ValueError(f"Expected {self.expected_n_times} time samples on axis 2, got {X_arr.shape[2]}")
        if not np.isfinite(X_arr).all():
            raise ValueError("Input EEG tensor contains NaN or Inf values.")
        return X_arr


class BandpassFilterBank(BaseEstimator, TransformerMixin):
    """Applies fixed zero-phase FIR Hamming bandpass filters per frequency band.

    Note: Channel filtering is strictly per-trial and per-channel (zero leakage).
    Uses pad='reflect_limited' so single 4.0s windows filter cleanly without boundary errors.

    Input shape:  (n_trials, n_channels, n_time_samples)
    Output shape: (n_trials, n_bands, n_channels, n_time_samples)
    """

    def __init__(self, sfreq=160.0, bands=((8.0, 12.0), (13.0, 30.0)), pad="reflect_limited"):
        self.sfreq = sfreq
        self.bands = bands
        self.pad = pad

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_arr = np.ascontiguousarray(X, dtype=np.float64)
        filtered_bands = [
            mne.filter.filter_data(
                X_arr,
                sfreq=self.sfreq,
                l_freq=float(l_freq),
                h_freq=float(h_freq),
                method="fir",
                phase="zero",
                fir_window="hamming",
                pad=self.pad,
                copy=True,
                verbose=False,
            )
            for l_freq, h_freq in self.bands
        ]
        return np.stack(filtered_bands, axis=1)


class FilterBankCSP(BaseEstimator, TransformerMixin):
    """Fits an independent MNE CSP block per frequency band and stacks log-variance features.

    Input shape:  (n_trials, n_bands, n_channels, n_time_samples)
    Output shape: (n_trials, n_bands * n_components)
    """

    def __init__(self, n_components=4, reg="ledoit_wolf", log=True):
        self.n_components = n_components
        self.reg = reg
        self.log = log

    def fit(self, X, y):
        self.csps_ = []
        for b in range(X.shape[1]):
            csp = CSP(n_components=self.n_components, reg=self.reg, log=self.log)
            csp.fit(np.ascontiguousarray(X[:, b, :, :], dtype=np.float64), y)
            self.csps_.append(csp)
        return self

    def transform(self, X):
        band_feats = [
            csp.transform(np.ascontiguousarray(X[:, b, :, :], dtype=np.float64))
            for b, csp in enumerate(self.csps_)
        ]
        return np.hstack(band_feats)
