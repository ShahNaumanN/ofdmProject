# channel_estimation.py

import numpy as np
from config import N_FFT, CP_LEN, DATA_CARRIERS
from modulation import generate_preamble_td, strip_cp


def estimate_channel(rx_preamble_td: np.ndarray) -> np.ndarray:
    """
    Estimate channel on DATA_CARRIERS using received preamble(s).
    rx_preamble_td: received time-domain samples for one or more preamble symbols
                    (with CP). Shape: [pre_len] or [n_reps, pre_len].
    Returns complex channel estimate H of length len(DATA_CARRIERS), averaged
    across all provided preambles.
    """
    tx_preamble_td = generate_preamble_td()
    tx_no_cp = strip_cp(tx_preamble_td)
    pre_len = len(tx_preamble_td)

    rx_arr = rx_preamble_td
    if rx_arr.ndim == 1:
        if len(rx_arr) % pre_len != 0:
            raise ValueError("Received preamble length mismatch.")
        # Flattened multiple preambles
        n_rep = len(rx_arr) // pre_len
        rx_arr = rx_arr.reshape(n_rep, pre_len)
    elif rx_arr.ndim == 2:
        if rx_arr.shape[1] != pre_len:
            raise ValueError("Received preamble length mismatch.")
    else:
        raise ValueError("Unexpected preamble dimensions.")

    H_accum = []
    eps = 1e-8
    for k in range(rx_arr.shape[0]):
        rx_no_cp = strip_cp(rx_arr[k])
        RX = np.fft.fft(rx_no_cp)
        TX = np.fft.fft(tx_no_cp)
        H_full = RX / (TX + eps)
        H_accum.append(H_full[DATA_CARRIERS])

    H_avg = np.mean(np.stack(H_accum, axis=0), axis=0)
    return H_avg.astype(np.complex64)


def equalize(H: np.ndarray, Y_data: np.ndarray, noise_var: float = 1e-3) -> np.ndarray:
    """
    MMSE-like equalization to avoid blowing up on deep fades.
    H: channel per carrier (len = #DATA_CARRIERS)
    Y_data: received data symbols (shape: [n_syms, #DATA_CARRIERS])
    noise_var: small regularization term to avoid division by tiny |H|^2
    Returns equalized symbols with same shape.
    """
    denom = (np.abs(H) ** 2)[None, :] + noise_var
    return Y_data * np.conj(H)[None, :] / denom
