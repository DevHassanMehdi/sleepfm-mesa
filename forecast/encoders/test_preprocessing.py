import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocessing import (  # noqa: E402
    resample_epoch, bandpass_notch_filter, zscore_epoch, build_zero_padded_multichannel,
)

RNG = np.random.RandomState(0)
EPOCH_128HZ = RNG.normal(size=3840).astype(np.float64)


def test_resample_epoch_length_and_no_nan():
    for target_fs in (64, 100, 128, 200):
        out = resample_epoch(EPOCH_128HZ, 128, target_fs)
        expected_len = round(3840 * target_fs / 128)
        assert abs(len(out) - expected_len) <= 1
        assert not np.any(np.isnan(out))
        assert not np.any(np.isinf(out))


def test_resample_epoch_is_a_pure_function_of_its_own_input():
    # Calling it with a completely different "other" epoch sitting
    # elsewhere shouldn't matter -- there's no shared state, no cache
    # keyed on anything but the array passed in.
    out1 = resample_epoch(EPOCH_128HZ, 128, 64)
    _ = resample_epoch(RNG.normal(size=3840), 128, 64)  # unrelated call in between
    out2 = resample_epoch(EPOCH_128HZ, 128, 64)
    np.testing.assert_array_equal(out1, out2)


def test_resample_epoch_identity_when_rates_match():
    out = resample_epoch(EPOCH_128HZ, 128, 128)
    np.testing.assert_array_almost_equal(out, EPOCH_128HZ, decimal=5)


def test_bandpass_notch_filter_no_nan_and_pure_function():
    out1 = bandpass_notch_filter(EPOCH_128HZ, fs=128, low_hz=0.5, high_hz=50.0, notch_hz=50.0)
    assert not np.any(np.isnan(out1))
    assert len(out1) == len(EPOCH_128HZ)
    _ = bandpass_notch_filter(RNG.normal(size=3840), fs=128, low_hz=0.5, high_hz=50.0)
    out2 = bandpass_notch_filter(EPOCH_128HZ, fs=128, low_hz=0.5, high_hz=50.0, notch_hz=50.0)
    np.testing.assert_array_equal(out1, out2)


def test_zscore_epoch_has_zero_mean_unit_std_on_simple_input():
    # Use a signal with no outliers so winsorizing is a no-op and the
    # result is an exact standard z-score.
    x = RNG.normal(loc=5.0, scale=2.0, size=10000)
    z = zscore_epoch(x, clip_quantiles=(0.001, 0.999))
    assert abs(z.mean()) < 1e-3
    assert abs(z.std() - 1.0) < 1e-2


def test_zscore_epoch_degenerate_constant_signal_does_not_nan():
    x = np.full(3840, 7.0)
    z = zscore_epoch(x)
    assert not np.any(np.isnan(z))
    np.testing.assert_array_equal(z, np.zeros_like(z))


# -- SleepLM's zero-padded multichannel builder (Gate 2 fix #3) ----------

def test_build_zero_padded_multichannel_unfilled_slots_are_exact_zero_no_nan():
    out = build_zero_padded_multichannel(EPOCH_128HZ, native_fs=128, target_fs=64,
                                          n_channels=10, filled_slot=7)
    assert out.shape == (10, 1920)
    for slot in range(10):
        if slot == 7:
            continue
        np.testing.assert_array_equal(out[slot], np.zeros(1920, dtype=np.float32))
    assert not np.any(np.isnan(out))
    assert not np.any(np.isinf(out))


def test_build_zero_padded_multichannel_degenerate_input_still_no_nan():
    # A constant (zero-variance) "real" signal in the filled slot must not
    # produce NaN -- zscore_epoch's std-floor guard applies there too. Not
    # asserting exact zero here: resample_poly's FIR filter doesn't
    # preserve a constant signal exactly at its boundaries (small ringing
    # artifacts), so the resampled signal going into z-score has tiny but
    # nonzero variance -- that's resample_epoch's own behavior, correctly
    # exercised by its own tests above, not something this test should
    # re-assert on top of a z-score.
    constant_epoch = np.full(3840, 3.0)
    out = build_zero_padded_multichannel(constant_epoch, native_fs=128, target_fs=64,
                                          n_channels=10, filled_slot=7)
    assert not np.any(np.isnan(out))
    assert not np.any(np.isinf(out))
    # unfilled channels are untouched by any of this and must still be exact zero
    for slot in range(10):
        if slot != 7:
            np.testing.assert_array_equal(out[slot], np.zeros(1920, dtype=np.float32))


def test_zscore_epoch_on_a_truly_constant_array_is_exactly_zero():
    # The direct, resample-free version of the degenerate-input guarantee:
    # zscore_epoch's own std-floor guard, isolated from resample_epoch's
    # unrelated boundary-ringing behavior.
    x = np.full(1920, 3.0)
    z = zscore_epoch(x, clip_quantiles=None)
    assert not np.any(np.isnan(z))
    np.testing.assert_array_equal(z, np.zeros(1920, dtype=np.float32))
