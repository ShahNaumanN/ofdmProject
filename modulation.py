# modulation.py

import numpy as np
from config import (
    N_FFT,
    CP_LEN,
    DATA_CARRIERS,
    BITS_PER_SYM,
    PREAMBLE_SEED,
    PREAMBLE_REPS,
)


def bits_to_bpsk(bits: np.ndarray) -> np.ndarray:
    """
    Map bits (0/1) to BPSK symbols (+1 / -1) on the real axis.
    """
    bits = bits.astype(np.int8)
    syms = 1 - 2 * bits  # 0 -> +1, 1 -> -1
    return syms.astype(np.complex64)


def bpsk_to_bits(syms: np.ndarray) -> np.ndarray:
    """
    Hard decision BPSK demapper (real axis).
    """
    re = np.real(syms)
    bits = (re < 0).astype(np.int8)
    return bits


def ofdm_symbol_from_bpsk(bpsk_syms: np.ndarray) -> np.ndarray:
    """
    Map BPSK symbols onto DATA_CARRIERS (positive freqs) in an N_FFT grid,
    mirror with Hermitian symmetry to keep the time-domain signal real, then
    IFFT to get the time-domain symbol.
    Returns complex time-domain OFDM symbol (no cyclic prefix).
    """
    if len(bpsk_syms) != len(DATA_CARRIERS):
        raise ValueError("bpsk_syms length must equal len(DATA_CARRIERS)")
    grid = np.zeros(N_FFT, dtype=np.complex64)
    grid[DATA_CARRIERS] = bpsk_syms
    # Mirror to negative frequencies (skip DC/Nyquist)
    neg_indices = (-DATA_CARRIERS) % N_FFT
    grid[neg_indices] = np.conj(bpsk_syms)
    # IFFT (note: numpy.fft.ifft uses 0..N-1 indexing)
    td = np.fft.ifft(grid)  # unitary scaling (1/N)
    return td.astype(np.complex64)


def add_cp(symbol_td: np.ndarray) -> np.ndarray:
    """
    Add cyclic prefix to one OFDM symbol.
    """
    cp = symbol_td[-CP_LEN:]
    return np.concatenate([cp, symbol_td])


def strip_cp(symbol_td_cp: np.ndarray) -> np.ndarray:
    """
    Remove cyclic prefix.
    """
    if len(symbol_td_cp) != N_FFT + CP_LEN:
        raise ValueError("Invalid symbol length for CP stripping.")
    return symbol_td_cp[CP_LEN:]


def generate_preamble_td() -> np.ndarray:
    """
    Generate a known OFDM preamble in time-domain (with CP).
    """
    rng = np.random.default_rng(PREAMBLE_SEED)
    bits = rng.integers(0, 2, size=len(DATA_CARRIERS) * BITS_PER_SYM, dtype=np.int8)
    bpsk = bits_to_bpsk(bits)
    sym_td = ofdm_symbol_from_bpsk(bpsk)
    sym_cp = add_cp(sym_td)
    return sym_cp.astype(np.complex64)


def ofdm_frame_modulate(bits: np.ndarray) -> np.ndarray:
    """
    Map a bitstream into multiple OFDM data symbols (time-domain, with CP),
    preceded by PREAMBLE_REPS identical preamble symbols.
    Returns complex baseband time-domain samples.
    """
    n_bits_per_ofdm_sym = len(DATA_CARRIERS) * BITS_PER_SYM
    # Pad bits if not multiple
    if len(bits) % n_bits_per_ofdm_sym != 0:
        pad_len = n_bits_per_ofdm_sym - (len(bits) % n_bits_per_ofdm_sym)
        bits = np.concatenate([bits, np.zeros(pad_len, dtype=np.int8)])

    n_syms = len(bits) // n_bits_per_ofdm_sym
    bits_reshaped = bits.reshape(n_syms, n_bits_per_ofdm_sym)

    data_symbols_td = []
    for i in range(n_syms):
        bpsk = bits_to_bpsk(bits_reshaped[i])
        sym_td = ofdm_symbol_from_bpsk(bpsk)
        sym_cp = add_cp(sym_td)
        data_symbols_td.append(sym_cp)

    preamble = generate_preamble_td()
    frame = np.concatenate([preamble] * PREAMBLE_REPS + data_symbols_td)
    return frame.astype(np.complex64)
