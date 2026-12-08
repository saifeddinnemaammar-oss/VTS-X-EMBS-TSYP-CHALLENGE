import numpy as np
from cabinguard.preprocessing.filtering import nlms_adaptive_filter, butterworth_bandpass, compute_snr
from cabinguard.preprocessing.calibration import (
    FeatureCalibrator,
    compute_individual_baseline,
    compute_shrinkage_weight,
    compute_shrunk_baseline,
)
from cabinguard.preprocessing.normalization import SeverityBand, classify_severity
from cabinguard.datasets.schema import CANONICAL_FEATURES


def test_butterworth_and_nlms_snr_gain():
    rng = np.random.default_rng(42)
    fs = 100.0
    t = np.arange(0, 10.0, 1.0 / fs)
    # Clean 1.2 Hz cardiac BCG proxy
    clean_bcg = 0.5 * np.sin(2 * np.pi * 1.2 * t)
    # Correlated vehicle chassis vibration at 18 Hz + broadband reference
    motion_ref = rng.normal(0, 1.0, size=len(t)) + 0.8 * np.sin(2 * np.pi * 18.0 * t)
    noisy_x = clean_bcg + 0.9 * motion_ref

    snr_before = compute_snr(clean_bcg, noisy_x)
    s_hat, w = nlms_adaptive_filter(noisy_x, motion_ref, M=32, mu=0.05, epsilon=1e-6)
    s_filt = butterworth_bandpass(s_hat, fs=fs, lowcut=0.3, highcut=15.0, order=4)
    snr_after = compute_snr(clean_bcg[200:], s_filt[200:])
    assert w.shape == (32,)
    assert snr_after > snr_before


def test_calibration_median_mad_and_shrinkage():
    rng = np.random.default_rng(7)
    x = rng.normal(loc=70.0, scale=4.0, size=6000)  # 60 s at 100 Hz
    c_i, sigma_i = compute_individual_baseline(x)
    assert abs(c_i - 70.0) < 0.5
    assert abs(sigma_i - 4.0) < 0.5

    w_300 = compute_shrinkage_weight(300, kappa=300)
    assert abs(w_300 - 0.5) < 1e-9

    c_t, s_t = compute_shrunk_baseline(c_i, sigma_i, mu_pop=72.0, sigma_pop=5.0, N_good=300, kappa=300)
    assert abs(c_t - 0.5 * (c_i + 72.0)) < 1e-6

    cal = FeatureCalibrator(CANONICAL_FEATURES, kappa=300, fs=100.0)
    X = np.zeros((600, len(CANONICAL_FEATURES)))
    X[:, 11] = rng.normal(70.0, 3.0, size=600)
    cal.fit(X, population_centers={"heart_rate": 72.0}, population_scales={"heart_rate": 5.0})
    assert cal.is_calibrated
    z = cal.transform(X[0])
    assert z.shape == (len(CANONICAL_FEATURES),)


def test_severity_bands():
    assert classify_severity(1.5) == SeverityBand.NORMAL
    assert classify_severity(-2.1) == SeverityBand.ELEVATED
    assert classify_severity(3.4) == SeverityBand.LARGE
    assert classify_severity(-4.6) == SeverityBand.EXTREME
