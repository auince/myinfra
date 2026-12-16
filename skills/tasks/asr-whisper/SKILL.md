---
name: asr-whisper
description: Automatic speech recognition (Whisper) optimization across audio Mel preprocessing, encoder self-attention/FFN, cross-attention KV caching, greedy/beam decode loop, RTF and WER/CER parity.
roles:
  - director
  - optimizer
tags:
  - audio
  - asr
  - whisper
  - inference
---

# Whisper ASR Optimization Skill

Optimize **Real-Time Factor (RTF = processing_time_s / audio_duration_s)** and long-clip **P95 latency** across end-to-end audio-to-text transcription while strictly preserving **WER / CER** parity over **100% of evaluated audio clips**:

1. **Audio Front-End & Log-Mel Spectrogram**
   - Avoid CPU-bound repeated STFT/Mel conversions and Python audio resampling stalls; compute log-Mel features cleanly on GPU/vectorized batches while matching reference feature tolerances and window framing.
2. **Encoder Self-Attention & Conv Stem**
   - Whisper encoders process fixed 30 s frames (`[B, 1500, d_model]`); optimize SDPA/Flash/contiguous QKV projections and GELU MLP paths to saturate SM compute efficiently.
3. **Decoder Autoregressive Loop & Cross-Attention KV Cache**
   - Precompute encoder cross-attention K/V states once per utterance and reuse self-attention KV slices cleanly without dynamic reallocation on every generated token; minimize CPU `.item()` EOS checks per decode step.
4. **Strict Parity & Coverage**
   - Keep language, task, beam/greedy settings, timestamp rules, and normalization identical; validate RTF improvement alongside WER/CER delta over every unique clip in Stage-2 confirmation.
