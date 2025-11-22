# rx.py

import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt
import argparse
import os
from datetime import datetime


def _make_figs_saver(save_dir: str):
    figs = []

    def add(fig, name):
        figs.append((fig, name))

    def finalize():
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d-%H%M%S")
            for fig, name in figs:
                fig.savefig(os.path.join(save_dir, f"{ts}-{name}.png"), bbox_inches="tight")
                plt.close(fig)
            print(f"Saved {len(figs)} figure(s) to {save_dir}")
        else:
            plt.show()

    return add, finalize


def _bits_to_bytes_with_len(bits: np.ndarray):
    """Decode bytes with a 16-bit big-endian length prefix.

    Returns (msg_bytes, msg_len, err_msg). If length looks invalid or there
    aren't enough bits, returns err_msg instead of raising.
    """
    if len(bits) < 16:
        return b"", 0, "not enough bits for length"
    length_bits = bits[:16]
    packed = np.packbits(length_bits, bitorder="big")
    msg_len = int(packed.view(">u2")[0])
    max_bytes = (len(bits) - 16) // 8
    if msg_len > max_bytes:
        return b"", msg_len, f"length {msg_len} exceeds payload capacity {max_bytes}"
    total_needed = 16 + msg_len * 8
    if len(bits) < total_needed:
        return b"", msg_len, "not enough bits for declared length"
    msg_bits = bits[16:16 + msg_len * 8]
    msg_bytes = np.packbits(msg_bits, bitorder="big").tobytes()
    return msg_bytes, msg_len, None

from config import (
    FS,
    CP_LEN,
    N_FFT,
    DATA_CARRIERS,
    BITS_PER_SYM,
    RECORD_MARGIN_S,
    PREAMBLE_REPS,
)
from modulation import (
    generate_preamble_td,
    strip_cp,
    bpsk_to_bits,
    bits_to_bpsk,
    ofdm_symbol_from_bpsk,
    add_cp,
)
from sync import find_frame_start
from channel_estimation import estimate_channel, equalize


def _parse_device_arg(val):
    """Return int if val looks like an integer, else return original string/None."""
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return val


def main():
    parser = argparse.ArgumentParser(description="OFDM audio receiver")
    parser.add_argument(
        "--loopback",
        action="store_true",
        help="Bypass speakers/mic and use the transmitted signal directly (debug).",
    )
    parser.add_argument(
        "--input-device",
        type=str,
        default=None,
        help="Input device name or index for sounddevice.",
    )
    parser.add_argument(
        "--output-device",
        type=str,
        default=None,
        help="Output device name or index for sounddevice.",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List audio devices and exit.",
    )
    parser.add_argument(
        "--save-plots",
        type=str,
        default=None,
        help="If set, save plots to this directory instead of showing them.",
    )
    args = parser.parse_args()
    args.input_device = _parse_device_arg(args.input_device)
    args.output_device = _parse_device_arg(args.output_device)

    add_fig, finalize_figs = _make_figs_saver(args.save_plots)

    if args.list_devices:
        print(sd.query_devices())
        return

    def resolve_device(dev, kind):
        """Resolve device by id or substring name; ensure it supports the direction."""
        if dev is None:
            return None
        if isinstance(dev, int):
            return dev
        devices = sd.query_devices()
        dev_l = dev.lower()
        for idx, info in enumerate(devices):
            name = str(info["name"]).lower()
            if dev_l in name:
                if kind == "input" and info["max_input_channels"] > 0:
                    return idx
                if kind == "output" and info["max_output_channels"] > 0:
                    return idx
        print(f"No {kind} device matching '{dev}'. Falling back to default.")
        return None

    # Load TX reference signal and bitstream
    tx_signal = np.load("tx_signal.npy")  # float32, real
    tx_bits = np.load("tx_bits.npy")      # int8

    print(f"Loaded tx_signal with length {len(tx_signal)} samples "
          f"({len(tx_signal)/FS*1e3:.3f} ms)")

    # Add margins (silence) before and after for safety
    margin_samples = int(RECORD_MARGIN_S * FS)
    padded = np.concatenate([
        np.zeros(margin_samples, dtype=np.float32),
        tx_signal,
        np.zeros(margin_samples, dtype=np.float32),
    ])

    if args.loopback:
        # Debug path: pretend we recorded exactly what we played
        print("Loopback mode: skipping audio I/O.")
        rx = padded.copy()
    else:
        input_dev = resolve_device(args.input_device, "input")
        output_dev = resolve_device(args.output_device, "output")

        # Duplex: play and record simultaneously
        print("Starting playback+record...")
        sd.default.samplerate = FS
        sd.default.channels = 1

        try:
            recorded = sd.playrec(
                padded,
                samplerate=FS,
                channels=1,
                dtype="float32",
                device=(input_dev, output_dev),
            )
        except Exception as e:
            print("Failed to start audio stream:", e)
            print("Available devices:")
            print(sd.query_devices())
            return
        sd.wait()
        print("Recording complete.")

        rx = recorded[:, 0].astype(np.float32)
        pre_norm_peak = float(np.max(np.abs(rx)))
        pre_rms = float(np.sqrt(np.mean(rx ** 2)))
        print(f"Recorded peak amplitude (before normalization): {pre_norm_peak:.4f}")
        print(f"Recorded RMS (before AGC): {pre_rms:.4f}")

    # Keep a copy before AGC for diagnostics
    rx_raw = rx.copy()

    # Simple AGC to target RMS before further processing
    rms = float(np.sqrt(np.mean(rx ** 2)) + 1e-9)
    target_rms = 0.3
    gain = min(target_rms / rms, 20.0)
    rx *= gain
    print(f"Applied AGC gain {gain:.2f}, new RMS {np.sqrt(np.mean(rx ** 2)):.4f}")

    # Convert to complex baseband (imag=0)
    rx_complex = rx.astype(np.complex64)

    # --- Synchronization ---
    print("Running synchronization...")
    preamble_td = generate_preamble_td()
    pre_len = len(preamble_td)
    total_pre_len = pre_len * PREAMBLE_REPS

    # Correlation for diagnostics
    corr = np.convolve(rx_complex, np.conj(preamble_td[::-1]), mode="valid")
    corr_mag = np.abs(corr)
    start_idx = find_frame_start(rx_complex)
    print(f"Estimated preamble start index: {start_idx}")
    expected_front_guard = margin_samples // 2
    if start_idx < expected_front_guard:
        print("Warning: preamble detected too early. Mic may not be hearing playback "
              "(check volume/devices) or sync failed.")
    if start_idx >= 0 and start_idx + pre_len < len(rx_complex):
        rx_seg = rx_complex[start_idx:start_idx + pre_len]
        metric = np.abs(np.vdot(rx_seg, preamble_td))
        print(f"Preamble correlation magnitude at estimate: {metric:.4f}")
        if metric < 0.1:
            print("Warning: very low preamble correlation. Check volume/alignment.")

    if start_idx < 0 or start_idx + total_pre_len >= len(rx_complex):
        print("Sync failed or out of bounds.")
        return

    rx_preamble_td = rx_complex[start_idx:start_idx + total_pre_len].reshape(
        PREAMBLE_REPS, pre_len
    )

    # After preamble, remaining is data symbols
    data_start = start_idx + total_pre_len
    rx_data_td = rx_complex[data_start:]

    # --- Channel estimation ---
    print("Estimating channel...")
    H = estimate_channel(rx_preamble_td)
    print("Estimated channel on", len(H), "carriers")

    # --- Split rx_data_td into OFDM symbols (with CP) ---
    sym_len = N_FFT + CP_LEN
    n_syms = len(rx_data_td) // sym_len
    if n_syms == 0:
        print("No complete OFDM data symbols found. Is volume too low or sync wrong?")
        return

    rx_data_td = rx_data_td[: n_syms * sym_len]
    rx_syms_td_cp = rx_data_td.reshape(n_syms, sym_len)

    # Remove CP and FFT each symbol
    rx_data_carriers = []
    for i in range(n_syms):
        no_cp = strip_cp(rx_syms_td_cp[i])
        Y = np.fft.fft(no_cp)  # full grid
        Y_data = Y[DATA_CARRIERS]
        rx_data_carriers.append(Y_data)

    rx_data_carriers = np.stack(rx_data_carriers, axis=0)  # shape: [n_syms, n_carriers]
    raw_flat = rx_data_carriers.reshape(-1)

    # Equalize
    rx_eq = equalize(H, rx_data_carriers)  # same shape

    # Flatten for demapping
    rx_flat = rx_eq.reshape(-1)

    # Decision-directed SNR/EVM estimate
    hard_syms = np.where(np.real(rx_flat) >= 0, 1.0, -1.0).astype(np.complex64)
    err = rx_flat - hard_syms
    noise_var = float(np.mean(np.abs(err) ** 2) + 1e-9)
    snr_db = 10 * np.log10(1.0 / noise_var)
    evm_rms = float(np.sqrt(noise_var))

    # Demap QPSK
    rx_bits = bpsk_to_bits(rx_flat)

    # Truncate to original bit length
    rx_bits = rx_bits[: len(tx_bits)]

    # Compute BER
    bit_errors = np.sum(tx_bits != rx_bits)
    ber = bit_errors / len(tx_bits)
    print(f"Bits: {len(tx_bits)}, Errors: {bit_errors}, BER = {ber:.5f}")
    print(f"Decision-directed SNR: {snr_db:.2f} dB, EVM(RMS): {evm_rms:.4f}")

    # Attempt message decode (expects 16-bit length prefix, big-endian)
    msg_bytes, msg_len, msg_err = _bits_to_bytes_with_len(rx_bits)
    if msg_err:
        print(f"Message decode skipped: {msg_err}")
    elif msg_len > 0:
        try:
            msg_text = msg_bytes.decode("utf-8", errors="replace")
            print(f"Decoded message ({msg_len} bytes): {msg_text}")
        except Exception as e:
            print(f"Failed to decode message bytes (len {msg_len}): {e}")

    # --- Plots ---
    # Waveform
    t = np.arange(len(rx)) / FS * 1e3
    fig = plt.figure()
    plt.title("Recorded waveform (after AGC)")
    plt.plot(t, rx)
    plt.xlabel("Time [ms]")
    plt.ylabel("Amplitude")
    plt.grid(True)
    add_fig(fig, "waveform")

    # Waveform before AGC
    t_raw = np.arange(len(rx_raw)) / FS * 1e3
    fig = plt.figure()
    plt.title("Recorded waveform (before AGC)")
    plt.plot(t_raw, rx_raw)
    plt.xlabel("Time [ms]")
    plt.ylabel("Amplitude")
    plt.grid(True)
    add_fig(fig, "waveform-raw")

    # Spectrum
    window = np.hanning(len(rx))
    RX = np.fft.rfft(rx * window)
    freqs = np.fft.rfftfreq(len(rx), 1 / FS)
    fig = plt.figure()
    plt.title("Magnitude spectrum of recording")
    plt.semilogy(freqs, np.abs(RX) + 1e-12)
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("|X(f)|")
    plt.grid(True)
    add_fig(fig, "spectrum")

    # Preamble correlation
    fig = plt.figure()
    plt.title("Preamble correlation magnitude")
    plt.plot(corr_mag)
    plt.axvline(start_idx, color="r", linestyle="--", label="detected start")
    plt.xlabel("Sample index")
    plt.ylabel("|corr|")
    plt.legend()
    plt.grid(True)
    add_fig(fig, "preamble-corr")

    # Channel response
    fig = plt.figure()
    plt.title("Estimated channel magnitude (data carriers)")
    plt.stem(DATA_CARRIERS, np.abs(H), use_line_collection=True)
    plt.xlabel("Carrier index")
    plt.ylabel("|H|")
    plt.grid(True)
    add_fig(fig, "channel-mag")

    fig = plt.figure()
    plt.title("Estimated channel phase (data carriers)")
    plt.stem(DATA_CARRIERS, np.angle(H), use_line_collection=True)
    plt.xlabel("Carrier index")
    plt.ylabel("Phase [rad]")
    plt.grid(True)
    add_fig(fig, "channel-phase")

    # Subcarrier placement
    pos_carriers = DATA_CARRIERS
    neg_carriers = (-DATA_CARRIERS) % N_FFT
    fig = plt.figure()
    plt.title("Subcarrier placement")
    plt.stem(pos_carriers, np.ones_like(pos_carriers), basefmt=" ", label="data (+)")
    plt.stem(neg_carriers, np.ones_like(neg_carriers) * 0.8, basefmt=" ", linefmt="C1-", markerfmt="C1o", label="data (- mirror)")
    plt.axhline(0, color="gray", lw=0.5)
    plt.xlabel("Subcarrier index (FFT bin)")
    plt.ylabel("Indicator")
    plt.legend()
    plt.grid(True)
    add_fig(fig, "subcarrier-placement")

    # TX reference: full frame waveform
    fig = plt.figure()
    plt.title("TX frame waveform (reference)")
    tx_t = np.arange(len(tx_signal)) / FS * 1e3
    plt.plot(tx_t, tx_signal)
    plt.xlabel("Time [ms]")
    plt.ylabel("Amplitude")
    plt.grid(True)
    add_fig(fig, "tx-waveform")

    # TX frame structure with CP highlighting (first few symbols)
    sym_len = N_FFT + CP_LEN
    n_bits_per_sym = len(DATA_CARRIERS) * BITS_PER_SYM
    n_syms_tx = len(tx_bits) // n_bits_per_sym
    total_syms = PREAMBLE_REPS + n_syms_tx
    max_syms_plot = min(total_syms, 6)
    fig, ax = plt.subplots()
    ax.plot(tx_t, tx_signal, lw=0.8)
    for idx in range(max_syms_plot):
        start = idx * sym_len / FS * 1e3
        cp_end = start + CP_LEN / FS * 1e3
        sym_end = start + sym_len / FS * 1e3
        color = "skyblue" if idx < PREAMBLE_REPS else "lightgreen"
        ax.axvspan(start, sym_end, color=color, alpha=0.2)
        ax.axvspan(start, cp_end, color="orange", alpha=0.3)
        ax.axvline(start, color="gray", lw=0.5)
        ax.axvline(sym_end, color="gray", lw=0.5)
    ax.set_xlim(0, sym_len * max_syms_plot / FS * 1e3)
    ax.set_title("Frame structure (preamble/data) with CP highlighted")
    ax.set_xlabel("Time [ms]")
    ax.set_ylabel("Amplitude")
    add_fig(fig, "frame-structure")

    # Single data symbol (time domain) with CP highlighted
    if n_syms_tx > 0:
        data_bits_first = tx_bits[:n_bits_per_sym]
        data_bpsk = bits_to_bpsk(data_bits_first)
        data_td = add_cp(ofdm_symbol_from_bpsk(data_bpsk))
        t_sym = np.arange(len(data_td)) / FS * 1e3
        fig = plt.figure()
        plt.title("Data OFDM symbol (time domain, real part)")
        plt.plot(t_sym, np.real(data_td))
        plt.axvspan(0, CP_LEN / FS * 1e3, color="orange", alpha=0.3, label="CP")
        plt.xlabel("Time [ms]")
        plt.ylabel("Amplitude")
        plt.grid(True)
        plt.legend()
        add_fig(fig, "data-symbol-time")

    # TX preamble waveform (baseband, with CP) and as transmitted (scaled real part)
    fig = plt.figure()
    plt.title("TX preamble (raw vs transmitted real part)")
    t_pre = np.arange(len(preamble_td)) / FS * 1e3
    plt.plot(t_pre, np.real(preamble_td), label="raw preamble (unit power)")
    # First transmitted preamble slice from tx_signal (already scaled/real)
    pre_tx = tx_signal[: len(preamble_td)]
    plt.plot(t_pre, pre_tx, label="as transmitted (real, scaled)")
    plt.xlabel("Time [ms]")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.grid(True)
    add_fig(fig, "tx-preamble-time")

    # TX preamble spectrum
    PRE_WIN = np.hanning(len(preamble_td))
    PRE_F = np.fft.fftshift(np.fft.fft(preamble_td * PRE_WIN))
    freqs_pre = np.fft.fftshift(np.fft.fftfreq(len(preamble_td), 1 / FS))
    fig = plt.figure()
    plt.title("TX preamble magnitude spectrum")
    plt.semilogy(freqs_pre, np.abs(PRE_F) + 1e-12)
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("|Preamble(f)|")
    plt.grid(True)
    add_fig(fig, "tx-preamble-spectrum")

    # TX data constellation (ideal BPSK on carriers, first symbol)
    n_bits_per_sym = len(DATA_CARRIERS) * BITS_PER_SYM
    n_syms_tx = len(tx_bits) // n_bits_per_sym
    bits_reshaped = tx_bits.reshape(n_syms_tx, n_bits_per_sym)
    tx_first_sym = bits_to_bpsk(bits_reshaped[0])
    fig = plt.figure()
    plt.title("TX data constellation (ideal, first OFDM symbol)")
    plt.scatter(np.real(tx_first_sym), np.imag(tx_first_sym), s=20)
    plt.axhline(0, color="gray", linewidth=0.5)
    plt.axvline(0, color="gray", linewidth=0.5)
    plt.xlabel("Real")
    plt.ylabel("Imag")
    plt.grid(True)
    add_fig(fig, "tx-constellation-ideal")

    # Constellations
    fig = plt.figure()
    plt.title("Constellation before equalization")
    plt.scatter(np.real(raw_flat), np.imag(raw_flat), s=5, alpha=0.5)
    plt.axhline(0, color="gray", linewidth=0.5)
    plt.axvline(0, color="gray", linewidth=0.5)
    plt.xlabel("Real")
    plt.ylabel("Imag")
    plt.grid(True)
    add_fig(fig, "constellation-raw")

    fig = plt.figure()
    plt.title("Constellation after equalization")
    plt.scatter(np.real(rx_flat), np.imag(rx_flat), s=5, alpha=0.5)
    plt.axhline(0, color="gray", linewidth=0.5)
    plt.axvline(0, color="gray", linewidth=0.5)
    plt.xlabel("Real")
    plt.ylabel("Imag")
    plt.grid(True)
    add_fig(fig, "constellation-eq")

    finalize_figs()


if __name__ == "__main__":
    main()
