# config.py

import numpy as np

# Sampling rate (use standard audio rate)
FS = 48_000  # Hz

# OFDM parameters
N_FFT = 64
CP_LEN = 16

# Use a subset of subcarriers for data (avoid DC and edges). We only list the
# positive-frequency carriers; the negative side is filled via Hermitian symmetry
# so that the time-domain signal stays real. Trimmed to inner carriers for better
# SNR with typical speaker/mic roll-off.
DATA_CARRIERS = np.array(list(range(8, 21)))  # 13 carriers on the + side

# BPSK modulation over real audio: 1 bit per symbol
BITS_PER_SYM = 1

# Number of OFDM data symbols in one frame
N_DATA_SYMS = 20

# Preamble: one OFDM symbol with known QPSK pattern on DATA_CARRIERS
PREAMBLE_SEED = 1234
PREAMBLE_REPS = 4  # send multiple preamble symbols for a stronger estimate

# Playback and record gain scaling
TX_AMPLITUDE = 0.6  # keep under 1.0 to avoid clipping

# Extra recording margin (silence at beginning / end), in seconds
RECORD_MARGIN_S = 0.8
