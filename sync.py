# sync.py

import numpy as np
from config import FS
from modulation import generate_preamble_td


def coarse_sync(rx: np.ndarray, preamble: np.ndarray) -> int:
    """
    Find the likely start index of the preamble in rx using correlation.
    Returns index of the first sample of the preamble in rx.
    """
    # Correlate rx with preamble (matched filter)
    corr = np.convolve(rx, np.conj(preamble[::-1]), mode="valid")
    mag = np.abs(corr)
    peak_index = np.argmax(mag)
    # For 'valid' mode, peak_index corresponds to the alignment where the first
    # sample of the preamble sits at rx[peak_index].
    return max(int(peak_index), 0)


def find_frame_start(rx: np.ndarray) -> int:
    """
    Convenience wrapper: generates the same preamble as TX and finds it in rx.
    """
    preamble = generate_preamble_td()
    idx = coarse_sync(rx, preamble)
    return idx
