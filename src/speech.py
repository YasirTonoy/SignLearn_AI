import io
import os
import queue
import struct
import subprocess
import threading
import wave

import numpy as np
from scipy import signal

try:
    import sounddevice as sd
except Exception:
    sd = None


def apply_ultron_dsp(pcm, sample_rate):
    """Transform clean TTS PCM float32 audio into a deep, metallic Ultron-style voice."""
    if pcm.size == 0:
        return pcm, sample_rate

    # Lower pitch ~3.2 semitones by playing synthesized audio at 0.83x sample rate
    # (paired with SpeechSynthesizer Rate=1 for crisp, measured Ultron cadence).
    ultron_sr = max(8000, int(sample_rate * 0.83))

    # 1. Subtle low-end chest boost (< 240 Hz)
    nyq = 0.5 * ultron_sr
    low_cutoff = min(0.95, 240.0 / nyq)
    b_low, a_low = signal.butter(2, low_cutoff, btype="low")
    low_band = signal.lfilter(b_low, a_low, pcm)

    # 2. Crisp metallic presence band (1.8 kHz - 4.5 kHz)
    bp_low = min(0.90, 1800.0 / nyq)
    bp_high = min(0.95, 4500.0 / nyq)
    if bp_high > bp_low:
        b_bp, a_bp = signal.butter(2, [bp_low, bp_high], btype="band")
        presence = signal.lfilter(b_bp, a_bp, pcm)
    else:
        presence = np.zeros_like(pcm)

    # 3. Short titanium comb resonance (6.5 ms & 12.5 ms micro-delays)
    d1 = max(1, int(0.0065 * ultron_sr))
    d2 = max(1, int(0.0125 * ultron_sr))
    comb = np.zeros_like(pcm)
    if len(pcm) > d1:
        comb[d1:] += 0.28 * pcm[:-d1]
    if len(pcm) > d2:
        comb[d2:] -= 0.16 * pcm[:-d2]

    # 4. Blend, apply subtle harmonic saturation, and soft-normalize
    mixed = 0.78 * pcm + 0.32 * low_band + 0.26 * presence + comb
    saturated = np.tanh(mixed * 1.45) / np.tanh(1.45)

    peak = float(np.max(np.abs(saturated)))
    if peak > 1e-5:
        saturated = saturated * (0.90 / peak)

    # Smooth 8 ms fade-in / fade-out to avoid clicks
    fade_len = min(len(saturated) // 4, int(0.008 * ultron_sr))
    if fade_len > 1:
        ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        saturated[:fade_len] *= ramp
        saturated[-fade_len:] *= ramp[::-1]

    return saturated.astype(np.float32), ultron_sr


class SpeechEngine:
    """Non-blocking Ultron-voiced TTS engine using Windows Speech + SciPy DSP."""

    def __init__(self, enabled=True, ultron_mode=True):
        self.enabled = bool(enabled) and os.name == "nt" and sd is not None
        self.ultron_mode = bool(ultron_mode)
        self._queue = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._process = None
        self._thread = None
        self._cache = {}

        if self.enabled:
            self._start_worker()

    def _start_worker(self):
        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "try { $synth.SelectVoice('Microsoft David Desktop') } catch {}; "
            "$synth.Rate = 1; "
            "$out = [Console]::OpenStandardOutput(); "
            "while (($line = [Console]::In.ReadLine()) -ne $null) { "
            "  if ($line -eq '__QUIT__') { break }; "
            "  if ($line.Trim().Length -eq 0) { continue }; "
            "  $ms = New-Object System.IO.MemoryStream; "
            "  $synth.SetOutputToWaveStream($ms); "
            "  $synth.Speak($line); "
            "  $bytes = $ms.ToArray(); "
            "  $lenBytes = [BitConverter]::GetBytes([int]$bytes.Length); "
            "  $out.Write($lenBytes, 0, 4); "
            "  $out.Write($bytes, 0, $bytes.Length); "
            "  $out.Flush(); "
            "  $ms.Dispose(); "
            "}"
        )
        try:
            self._process = subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", ps_script],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            self.enabled = False
            self._process = None
            return

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _synthesize_wav(self, text):
        if (
            self._process is None
            or self._process.stdin is None
            or self._process.stdout is None
        ):
            return None

        clean = text.replace("\n", " ").replace("\r", " ").strip()
        if not clean:
            return None

        self._process.stdin.write((clean + "\n").encode("utf-8"))
        self._process.stdin.flush()

        header = self._process.stdout.read(4)
        if len(header) < 4:
            return None

        length = struct.unpack("<i", header)[0]
        if length <= 44:
            return None

        wav_bytes = bytearray()
        while len(wav_bytes) < length:
            chunk = self._process.stdout.read(length - len(wav_bytes))
            if not chunk:
                return None
            wav_bytes.extend(chunk)

        with wave.open(io.BytesIO(bytes(wav_bytes)), "rb") as wf:
            sr = wf.getframerate()
            channels = wf.getnchannels()
            pcm = (
                np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
                .astype(np.float32)
                / 32768.0
            )

        if channels > 1:
            pcm = pcm.reshape(-1, channels).mean(axis=1)

        if self.ultron_mode:
            return apply_ultron_dsp(pcm, sr)
        return pcm, sr

    def _run(self):
        while not self._stop_event.is_set():
            try:
                text = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if text is None:
                break

            try:
                cached = self._cache.get(text)
                if cached is None:
                    result = self._synthesize_wav(text)
                    if result is None:
                        continue
                    if len(self._cache) >= 64:
                        self._cache.clear()
                    self._cache[text] = result
                else:
                    result = cached

                audio, sr = result
                if not self._stop_event.is_set() and self.enabled:
                    sd.stop()
                    sd.play(audio, sr)
            except Exception:
                continue

    def speak(self, text):
        """Queue a phrase to be spoken asynchronously in Ultron voice."""
        if not self.enabled or not text:
            return

        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

        try:
            self._queue.put_nowait(str(text).strip())
        except queue.Full:
            pass

    def toggle(self):
        """Toggle voice output on or off."""
        if os.name != "nt" or sd is None:
            return False
        if not self.enabled and self._process is None:
            self.enabled = True
            self._start_worker()
            return self.enabled
        self.enabled = not self.enabled
        if not self.enabled:
            try:
                sd.stop()
            except Exception:
                pass
        return self.enabled

    def close(self):
        self._stop_event.set()
        try:
            if sd is not None:
                sd.stop()
        except Exception:
            pass
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass

        if self._process is not None:
            try:
                if self._process.stdin is not None:
                    self._process.stdin.write(b"__QUIT__\n")
                    self._process.stdin.flush()
                    self._process.stdin.close()
                self._process.wait(timeout=2)
            except Exception:
                self._process.kill()
            self._process = None
