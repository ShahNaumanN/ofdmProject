# OFDM Audio Modem (MacBook Speakers + Mic)

This project implements a simple OFDM modem in Python, using your MacBook
speakers as the **transmitter** and the built-in microphone as the **receiver**.

It uses:
- QPSK modulation
- N_FFT = 64
- CP length = 16
- A known OFDM preamble for synchronization + channel estimation

## 1. Install dependencies

```bash
python3 -m venv venv
source venv/bin/activate  # on macOS
pip install numpy scipy sounddevice matplotlib

