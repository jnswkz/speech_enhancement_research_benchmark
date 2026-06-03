import numpy as np

from se_research.metrics.core import si_sdr_db, snr_db


def test_snr_improves_for_cleaner_signal():
    rng = np.random.default_rng(0)
    clean = rng.normal(size=16000).astype(np.float32)
    noisy = clean + 0.5 * rng.normal(size=16000).astype(np.float32)
    cleaner = clean + 0.1 * rng.normal(size=16000).astype(np.float32)
    assert snr_db(clean, cleaner) > snr_db(clean, noisy)


def test_si_sdr_is_finite():
    clean = np.sin(np.linspace(0, 10, 16000)).astype(np.float32)
    estimate = clean + 0.01 * np.random.default_rng(1).normal(size=16000).astype(np.float32)
    value = si_sdr_db(clean, estimate)
    assert np.isfinite(value)
