# tx.py

import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

from config import (
    FS,
    N_DATA_SYMS,
    DATA_CARRIERS,
    BITS_PER_SYM,
    TX_AMPLITUDE,
)
from modulation import ofdm_frame_modulate


def _bytes_to_bits(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="big").astype(np.int8)


def main():
    parser = argparse.ArgumentParser(description="OFDM audio transmitter")
    parser.add_argument("--text", type=str, default=None, help="Text message to send (UTF-8)")
    args = parser.parse_args()

    rng = np.random.default_rng(42)

    n_bits_per_ofdm_sym = len(DATA_CARRIERS) * BITS_PER_SYM
    total_bits = n_bits_per_ofdm_sym * N_DATA_SYMS

    if args.text:
        msg_bytes = args.text.encode("utf-8")
        header = len(msg_bytes).to_bytes(2, "big")  # up to 65535 bytes
        bits_payload = np.concatenate([
            _bytes_to_bits(header),
            _bytes_to_bits(msg_bytes),
        ])
        if len(bits_payload) > total_bits:
            raise ValueError(f"Message too long for frame: need {len(bits_payload)} bits, have {total_bits}")
        pad_len = total_bits - len(bits_payload)
        bits = np.concatenate([bits_payload, np.zeros(pad_len, dtype=np.int8)])
        print(f"Sending text ({len(msg_bytes)} bytes) with {pad_len} pad bits")
    else:
        bits = rng.integers(0, 2, size=total_bits, dtype=np.int8)
        print("Sending random bits")

    frame = ofdm_frame_modulate(bits)  # complex baseband

    # Real audio: take real part only (imag part lost -> simplistic)
    # For a more "correct" passband system you'd upconvert, but for
    # this educational demo we directly play the real part.
    tx_signal = np.real(frame)

    # Normalize to desired amplitude
    tx_signal = tx_signal / np.max(np.abs(tx_signal) + 1e-9)
    tx_signal = (TX_AMPLITUDE * tx_signal).astype(np.float32)

    # Save for RX to know the reference
    np.save("tx_signal.npy", tx_signal)
    np.save("tx_bits.npy", bits)

    # Also save a wav file for inspection or manual playback
    wavfile.write("tx_ofdm.wav", FS, tx_signal)

    print("Generated tx_signal.npy, tx_bits.npy and tx_ofdm.wav")
    print(f"Duration: {len(tx_signal) / FS:.3f} s, bits: {len(bits)}")

    # Optional: plot waveform and spectrum
    t = np.arange(len(tx_signal)) / FS
    plt.figure()
    plt.title("Time-domain waveform (real part)")
    plt.plot(t, tx_signal)
    plt.xlabel("Time [s]")
    plt.ylabel("Amplitude")

    # Spectrum
    TX = np.fft.rfft(tx_signal * np.hanning(len(tx_signal)))
    freqs = np.fft.rfftfreq(len(tx_signal), 1 / FS)
    plt.figure()
    plt.title("Magnitude spectrum")
    plt.semilogy(freqs, np.abs(TX) + 1e-9)
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("|X(f)|")

    plt.show()


if __name__ == "__main__":
    main()
