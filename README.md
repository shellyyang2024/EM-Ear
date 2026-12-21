# EM-Ear

[![IEEE SECON 2027](https://img.shields.io/badge/IEEE_SECON-2027-orange)](https://secon2027.ieee-secon.org/)

Code repository for IEEE SECON 2027 Submission #1571394929:
**EM-Ear: Long-Range Through-Wall Eavesdropping via Far-Field Audio EM Side-Channel**.

## Contents

- **rx.grc**: GNU Radio flowgraph for USRP-based EM signal acquisition
- **demod.py**: Offline demodulation of raw EM data collected by USRP
- **denoising.m**: Normalization and denoising of demodulated data
- **EM T-UNet/**: 16 kHz ParallelWaveGAN vocoder configuration, checkpoint, and evaluation code
- **samples/**: Reconstructed audio samples
- **vedio.mp4**: Demo video

## GNU Radio Flowgraph

`rx.grc` implements the USRP capture front end and a real-time monitoring branch

## Vocoder

`EM T-UNet/checkpoint-400000steps.pkl` is the 16 kHz ParallelWaveGAN vocoder checkpoint used to synthesize waveforms from enhanced Mel spectrograms. `EM T-UNet/config-16k.yml` specifies a 16 kHz sampling rate, 80 Mel bands from 80 to 7600 Hz, FFT size 1024, hop size 256, and 400k training steps. 

