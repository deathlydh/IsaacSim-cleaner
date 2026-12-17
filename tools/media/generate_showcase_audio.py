"""Studio-grade minimal cinematic tech score + synced robotics foley generator for CleanBot S1.

Generates a mastered 48 kHz Stereo WAV soundtrack (`reports/showcase/_raw/showcase_audio.wav`)
designed specifically for high-end hardware product films (Apple / Figure AI / Rivian aesthetic):
  - Warm analog-style polyphonic chord pads (Dm9 -> Bbmaj7 -> Fmaj9 -> C6/9) with dynamic LPF sweep
  - Deep tight sub-bass pulse + silky muted stereo ping-pong arpeggio + subtle brushed minimal groove
  - Realistic brushless EV 4WD hum, snow-auger discharge rush, mechanical quick-hitch lock click,
    polite EV pedestrian yield chime + auger spin-down, indoor quiet vacuum airflow, and silky air whooshes.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy import signal
import soundfile as sf

SR = 48000


def midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def butter_filter(x: np.ndarray, cutoff: float | tuple[float, float], btype: str = "low", order: int = 3) -> np.ndarray:
    nyq = 0.5 * SR
    if isinstance(cutoff, tuple):
        wn = [max(1e-4, min(0.99, cutoff[0] / nyq)), max(1e-4, min(0.99, cutoff[1] / nyq))]
    else:
        wn = max(1e-4, min(0.99, cutoff / nyq))
    sos = signal.butter(order, wn, btype=btype, output="sos")
    return signal.sosfilt(sos, x, axis=0).astype(np.float32)


def add_stereo_reverb(stereo: np.ndarray, wet: float = 0.28, decay: float = 0.58) -> np.ndarray:
    """Lush prime-tap Schroeder-style stereo hall reverb for wide studio space."""
    n = stereo.shape[0]
    out_l = np.zeros(n, dtype=np.float32)
    out_r = np.zeros(n, dtype=np.float32)
    # Prime tap delays in ms (distinct L/R for natural wide stereo image)
    taps_l = [29.7, 43.1, 61.3, 83.9, 113.7, 151.1, 197.3]
    taps_r = [33.1, 47.9, 67.7, 91.1, 127.3, 163.7, 211.1]
    mono = 0.5 * (stereo[:, 0] + stereo[:, 1])
    for i, (dl_ms, dr_ms) in enumerate(zip(taps_l, taps_r)):
        g = (decay ** (i + 1)) * 0.34
        dl = int(dl_ms * SR / 1000.0)
        dr = int(dr_ms * SR / 1000.0)
        if dl < n:
            out_l[dl:] += mono[: n - dl] * g
        if dr < n:
            out_r[dr:] += mono[: n - dr] * g
    wet_sig = np.stack([out_l, out_r], axis=1)
    wet_sig = butter_filter(wet_sig, 3600.0, "low", order=2)
    return (1.0 - wet) * stereo + wet * wet_sig


def env_fade(n: int, attack_s: float, release_s: float) -> np.ndarray:
    env = np.ones(n, dtype=np.float32)
    na = min(n // 2, max(1, int(attack_s * SR)))
    nr = min(n // 2, max(1, int(release_s * SR)))
    env[:na] = np.sin(0.5 * np.pi * np.linspace(0.0, 1.0, na, dtype=np.float32)) ** 2
    env[n - nr :] = np.sin(0.5 * np.pi * np.linspace(1.0, 0.0, nr, dtype=np.float32)) ** 2
    return env


def synth_analog_pad(duration_s: float, bpm: float = 100.0) -> np.ndarray:
    """Warm stereo polyphonic analog chord pad (Dm9 -> Bbmaj7 -> Fmaj9 -> C6/9)."""
    n = int(round(duration_s * SR))
    buf = np.zeros((n, 2), dtype=np.float32)
    bar_s = 4.0 * 60.0 / bpm  # 2.40s per bar

    # Rich open voicings (MIDI notes)
    chords = [
        [50, 57, 65, 72, 76],  # Dm9
        [46, 53, 62, 69, 74],  # Bbmaj7
        [53, 60, 69, 76, 79],  # Fmaj9
        [48, 55, 64, 69, 74],  # C6/9
    ]

    bar_idx = 0
    while bar_idx * bar_s < duration_s:
        t0 = bar_idx * bar_s
        t1 = min(duration_s, (bar_idx + 1) * bar_s + 0.35)
        i0, i1 = int(t0 * SR), int(t1 * SR)
        seg_n = i1 - i0
        if seg_n < 100:
            break
        tt = np.arange(seg_n, dtype=np.float64) / SR
        chord = chords[bar_idx % len(chords)]
        # On final resolution bar (>=51.5s), hold warm Fmaj9 / Dm9 chord
        if t0 >= 50.4:
            chord = [50, 57, 65, 69, 76]

        seg = np.zeros((seg_n, 2), dtype=np.float32)
        for ni, midi in enumerate(chord):
            base_f = midi_to_hz(midi)
            # Soft warm detuned pair (saw-ish odd/even muted harmonics + pure sine body)
            for det_c, pan in ((-6.5, 0.25), (-2.0, 0.45), (2.0, 0.55), (6.5, 0.75)):
                f = base_f * (2.0 ** (det_c / 1200.0))
                ph = 2.0 * np.pi * f * tt + (ni * 0.73 + det_c)
                wave = (
                    0.55 * np.sin(ph)
                    + 0.26 * np.sin(2.0 * ph)
                    + 0.13 * np.sin(3.0 * ph)
                    + 0.06 * np.sin(4.0 * ph)
                ).astype(np.float32)
                seg[:, 0] += wave * (1.0 - pan)
                seg[:, 1] += wave * pan

        seg /= (len(chord) * 4.0)
        seg *= env_fade(seg_n, 0.38, 0.55)[:, None]
        buf[i0:i1] += seg
        bar_idx += 1

    # Dynamic expressive brightness contour across the 56s film
    low_pad = butter_filter(buf, 520.0, "low", order=3)
    bright_pad = butter_filter(buf, 2200.0, "low", order=3)
    t_arr = np.arange(n, dtype=np.float32) / SR
    # Gently opens up from Hook (0.35) -> Peak action (0.85) -> Calm indoor (0.55) -> Warm Outro (0.40)
    bright_curve = np.interp(
        t_arr,
        [0.0, 4.5, 6.5, 13.0, 24.5, 29.0, 35.5, 43.5, 51.0, 56.0],
        [0.25, 0.55, 0.45, 0.85, 0.90, 0.50, 0.82, 0.68, 0.48, 0.22],
    ).astype(np.float32)
    out = low_pad * (1.0 - bright_curve[:, None]) + bright_pad * bright_curve[:, None]

    # Subtle musical sidechain breathing on beats during active sections (6s..50.5s)
    beat_s = 60.0 / bpm
    beat_phase = (t_arr % beat_s) / beat_s
    duck = 1.0 - 0.16 * np.exp(-beat_phase * 7.5)
    active_mask = np.clip((t_arr - 5.5) / 1.5, 0.0, 1.0) * np.clip((51.5 - t_arr) / 2.0, 0.0, 1.0)
    out *= (1.0 - active_mask + active_mask * duck)[:, None]
    return add_stereo_reverb(out, wet=0.34, decay=0.60) * 0.46


def synth_sub_bass(duration_s: float, bpm: float = 100.0) -> np.ndarray:
    """Deep warm cinema sub-bass following chord roots."""
    n = int(round(duration_s * SR))
    out = np.zeros(n, dtype=np.float32)
    bar_s = 4.0 * 60.0 / bpm
    roots = [38, 34, 41, 36]  # D2, Bb1, F2, C2

    bar_idx = 0
    while bar_idx * bar_s < duration_s:
        t0 = bar_idx * bar_s
        t1 = min(duration_s, (bar_idx + 1) * bar_s)
        i0, i1 = int(t0 * SR), int(t1 * SR)
        seg_n = i1 - i0
        if seg_n < 100:
            break
        tt = np.arange(seg_n, dtype=np.float64) / SR
        midi = 38 if t0 >= 50.4 else roots[bar_idx % len(roots)]
        f = midi_to_hz(midi)
        ph = 2.0 * np.pi * f * tt
        wave = (0.82 * np.sin(ph) + 0.18 * np.sin(2.0 * ph)).astype(np.float32)
        wave *= env_fade(seg_n, 0.08, 0.12)
        out[i0:i1] += wave
        bar_idx += 1

    # Gentle rhythmic 8th-note energy pulse in action sections
    t_arr = np.arange(n, dtype=np.float32) / SR
    eighth = 0.5 * 60.0 / bpm
    pulse = 0.72 + 0.28 * np.exp(-((t_arr % eighth) / eighth) * 4.5)
    groove_on = np.clip((t_arr - 6.0) / 1.0, 0.0, 1.0) * np.clip((51.0 - t_arr) / 1.5, 0.0, 1.0)
    out *= (1.0 - groove_on) * 0.65 + groove_on * pulse
    out = butter_filter(out, 150.0, "low", order=3)
    return np.stack([out, out], axis=1) * 0.34


def synth_minimal_pluck_arp(duration_s: float, bpm: float = 100.0) -> np.ndarray:
    """Silky muted kalimba/pluck arpeggio with stereo ping-pong echo (Apple/Figure style)."""
    n = int(round(duration_s * SR))
    buf = np.zeros((n, 2), dtype=np.float32)
    step_s = 0.5 * 60.0 / bpm  # 8th notes (0.30s)
    bar_s = 4.0 * 60.0 / bpm

    # Subtle modern pentatonic motifs per chord bar
    patterns = [
        [62, 69, 72, 76, 72, 69, 65, 69],  # Dm9
        [62, 65, 69, 74, 69, 65, 62, 65],  # Bbmaj7
        [65, 69, 72, 76, 79, 76, 72, 69],  # Fmaj9
        [64, 67, 72, 74, 72, 67, 64, 67],  # C6/9
    ]

    step_idx = 0
    while step_idx * step_s < 50.6:
        t0 = step_idx * step_s
        # Enter gently at 5.8s, soften briefly at 25.5..29.5s (pedestrian safety yield), exit at 50.5s
        if t0 < 5.7:
            step_idx += 1
            continue
        bar_i = int(t0 // bar_s)
        pat = patterns[bar_i % len(patterns)]
        midi = pat[step_idx % len(pat)]
        f = midi_to_hz(midi)
        note_n = int(0.42 * SR)
        i0 = int(t0 * SR)
        i1 = min(n, i0 + note_n)
        sn = i1 - i0
        if sn <= 10:
            break
        tt = np.arange(sn, dtype=np.float64) / SR
        # Warm muted pluck: fast exponential harmonic decay
        e_body = np.exp(-tt * 9.5)
        e_atk = 1.0 - np.exp(-tt * 280.0)
        e_harm = np.exp(-tt * 24.0)
        w = (e_atk * (0.78 * e_body * np.sin(2.0 * np.pi * f * tt) + 0.22 * e_harm * np.sin(4.0 * np.pi * f * tt))).astype(np.float32)
        vel = 0.65 if (step_idx % 2 == 1) else 1.0
        if 25.2 <= t0 <= 29.8:
            vel *= 0.45
        pan = 0.35 if (step_idx % 2 == 0) else 0.65
        buf[i0:i1, 0] += w * vel * (1.0 - pan)
        buf[i0:i1, 1] += w * vel * pan
        step_idx += 1

    # Stereo dotted-8th ping-pong delay
    d1 = int(0.45 * SR)
    d2 = int(0.90 * SR)
    delayed = buf.copy()
    if d1 < n:
        delayed[d1:, 0] += buf[: n - d1, 1] * 0.34
        delayed[d1:, 1] += buf[: n - d1, 0] * 0.34
    if d2 < n:
        delayed[d2:, 0] += buf[: n - d2, 0] * 0.16
        delayed[d2:, 1] += buf[: n - d2, 1] * 0.16

    delayed = butter_filter(delayed, 2600.0, "low", order=2)
    return add_stereo_reverb(delayed, wet=0.30, decay=0.52) * 0.22


def synth_minimal_percussion(duration_s: float, bpm: float = 100.0) -> np.ndarray:
    """Refined tight minimal electronic pulse (soft muted kick + delicate brushed hat)."""
    rng = np.random.default_rng(42)
    n = int(round(duration_s * SR))
    buf = np.zeros((n, 2), dtype=np.float32)
    beat_s = 60.0 / bpm
    half_beat = 0.5 * beat_s

    # Soft tight kick on beats 1 & 3 (from 6.0s to 50.4s, paused during 26.5..29.6s pedestrian stop)
    b = 0
    while b * beat_s < 50.2:
        t0 = b * beat_s
        if t0 >= 6.0 and not (26.4 <= t0 <= 29.5):
            if b % 2 == 0:
                kn = int(0.14 * SR)
                i0 = int(t0 * SR)
                i1 = min(n, i0 + kn)
                sn = i1 - i0
                tt = np.arange(sn, dtype=np.float64) / SR
                freq = 44.0 + 78.0 * np.exp(-tt * 38.0)
                ph = 2.0 * np.pi * np.cumsum(freq) / SR
                kick = (np.sin(ph) * np.exp(-tt * 21.0) * (1.0 - np.exp(-tt * 500.0))).astype(np.float32)
                amp = 0.28 if t0 >= 12.5 else 0.18
                buf[i0:i1, 0] += kick * amp
                buf[i0:i1, 1] += kick * amp
        b += 1

    # Delicate brushed hi-hat / shaker pulse on 8ths (from 12.6s to 49.8s)
    h = 0
    while h * half_beat < 49.8:
        t0 = h * half_beat
        if t0 >= 12.6 and not (26.4 <= t0 <= 29.6):
            hn = int(0.045 * SR)
            i0 = int(t0 * SR)
            i1 = min(n, i0 + hn)
            sn = i1 - i0
            tt = np.arange(sn, dtype=np.float64) / SR
            nz = rng.standard_normal(sn).astype(np.float32)
            nz = butter_filter(nz, (6500.0, 12500.0), "band", order=2)
            env = (np.exp(-tt * 85.0) * (1.0 - np.exp(-tt * 900.0))).astype(np.float32)
            vel = 0.055 if (h % 2 == 1) else 0.030
            pan = 0.45 if (h % 2 == 0) else 0.58
            buf[i0:i1, 0] += nz * env * vel * (1.0 - pan)
            buf[i0:i1, 1] += nz * env * vel * pan
        h += 1

    return buf


def synth_synced_foley(duration_s: float) -> np.ndarray:
    """Subtle, realistic, time-synced robotics foley & cinema transition air sweeps."""
    rng = np.random.default_rng(108)
    n = int(round(duration_s * SR))
    buf = np.zeros((n, 2), dtype=np.float32)

    def add_whoosh(center_s: float, dur_s: float = 0.55, amp: float = 0.11, pan_dir: float = 0.3) -> None:
        i0 = max(0, int((center_s - dur_s * 0.5) * SR))
        i1 = min(n, int((center_s + dur_s * 0.5) * SR))
        sn = i1 - i0
        if sn < 100:
            return
        nz = rng.standard_normal(sn).astype(np.float32)
        low_air = butter_filter(nz, (110.0, 950.0), "band", order=2)
        env = np.maximum(0.0, np.sin(np.pi * np.linspace(0.0, 1.0, sn, dtype=np.float32))) ** 2.2
        pan = np.linspace(0.5 - pan_dir, 0.5 + pan_dir, sn, dtype=np.float32)
        buf[i0:i1, 0] += low_air * env * amp * (1.0 - pan)
        buf[i0:i1, 1] += low_air * env * amp * pan

    def add_snow_clearing(t_start: float, t_end: float, amp: float = 0.085, spin_down_end: bool = False) -> None:
        i0, i1 = int(t_start * SR), min(n, int(t_end * SR))
        sn = i1 - i0
        if sn < 200:
            return
        tt = np.arange(sn, dtype=np.float64) / SR
        # Realistic rushing snow spray (stereo gently modulated pink/band noise)
        nz_l = butter_filter(rng.standard_normal(sn).astype(np.float32), (550.0, 3200.0), "band", order=2)
        nz_r = butter_filter(rng.standard_normal(sn).astype(np.float32), (600.0, 3400.0), "band", order=2)
        # Subtle auger blade flutter at ~11 Hz
        flutter = (0.82 + 0.18 * np.sin(2.0 * np.pi * 11.5 * tt)).astype(np.float32)
        # Quiet brushless electric 4WD + auger hum
        f_base = np.linspace(145.0, 62.0, sn) if spin_down_end else np.full(sn, 145.0)
        ph = 2.0 * np.pi * np.cumsum(f_base) / SR
        motor = (0.28 * np.sin(ph) + 0.12 * np.sin(2.0 * ph)).astype(np.float32)
        env = env_fade(sn, 0.30, 0.65 if spin_down_end else 0.35)
        if spin_down_end:
            env *= np.linspace(1.0, 0.15, sn, dtype=np.float32)
        buf[i0:i1, 0] += (nz_l * flutter * 0.72 + motor * 0.28) * env * amp
        buf[i0:i1, 1] += (nz_r * flutter * 0.72 + motor * 0.28) * env * amp

    def add_indoor_vacuum(t_start: float, t_end: float, amp: float = 0.068) -> None:
        i0, i1 = int(t_start * SR), min(n, int(t_end * SR))
        sn = i1 - i0
        if sn < 200:
            return
        tt = np.arange(sn, dtype=np.float64) / SR
        # Smooth refined indoor brushless airflow (warmer, quieter than outdoor snow)
        air_l = butter_filter(rng.standard_normal(sn).astype(np.float32), (280.0, 1450.0), "band", order=3)
        air_r = butter_filter(rng.standard_normal(sn).astype(np.float32), (300.0, 1550.0), "band", order=3)
        turbine = (0.22 * np.sin(2.0 * np.pi * 215.0 * tt) + 0.09 * np.sin(2.0 * np.pi * 430.0 * tt)).astype(np.float32)
        env = env_fade(sn, 0.45, 0.55)
        buf[i0:i1, 0] += (air_l * 0.75 + turbine * 0.25) * env * amp
        buf[i0:i1, 1] += (air_r * 0.75 + turbine * 0.25) * env * amp

    def add_soft_chime(t_start: float, notes_midi: list[float], spacing_s: float = 0.14, amp: float = 0.12) -> None:
        for k, m in enumerate(notes_midi):
            i0 = int((t_start + k * spacing_s) * SR)
            dn = int(0.65 * SR)
            i1 = min(n, i0 + dn)
            sn = i1 - i0
            if sn < 50:
                continue
            tt = np.arange(sn, dtype=np.float64) / SR
            f = midi_to_hz(m)
            tone = (np.sin(2.0 * np.pi * f * tt) * np.exp(-tt * 6.5) * (1.0 - np.exp(-tt * 350.0))).astype(np.float32)
            buf[i0:i1, 0] += tone * amp
            buf[i0:i1, 1] += tone * amp

    def add_quick_hitch_latch(t_start: float, amp: float = 0.14) -> None:
        i0 = int(t_start * SR)
        dn = int(0.18 * SR)
        i1 = min(n, i0 + dn)
        sn = i1 - i0
        if sn < 50:
            return
        tt = np.arange(sn, dtype=np.float64) / SR
        # Clean refined mechanical latch thunk + crisp click
        thunk = (np.sin(2.0 * np.pi * (190.0 * np.exp(-tt * 28.0)) * tt) * np.exp(-tt * 35.0)).astype(np.float32)
        click = butter_filter(rng.standard_normal(sn).astype(np.float32), (1800.0, 4800.0), "band", order=2) * np.exp(-tt * 65.0).astype(np.float32)
        sig = (thunk * 0.65 + click * 0.55) * amp
        buf[i0:i1, 0] += sig
        buf[i0:i1, 1] += sig

    # 1. Scene transition cinema air whooshes (aligned to exact 56s segment boundaries)
    for t_cut, pdir in ((5.7, 0.25), (9.6, -0.20), (12.4, 0.28), (24.0, -0.25), (29.4, 0.22), (34.8, -0.25), (38.8, 0.20), (42.8, -0.25), (50.3, 0.15)):
        add_whoosh(t_cut, dur_s=0.52, amp=0.10, pan_dir=pdir)

    # 2. Hook: outdoor snow clearing rush + brushless 4WD hum
    add_snow_clearing(0.15, 5.6, amp=0.095)

    # 3. Modular Quick-Hitch morph latch (right when Snow Blower morphs into Vacuum at ~7.6s) + 1-click UI chime (~10.1s)
    add_quick_hitch_latch(7.65, amp=0.13)
    add_soft_chime(10.15, [76, 81], spacing_s=0.11, amp=0.09)

    # 4. E1 autonomous snow clearing
    add_snow_clearing(12.6, 23.8, amp=0.072)

    # 5. Pedestrian safety: snow clearing approaches, polite EV chime at 26.2s, smooth auger spin-down to quiet yield!
    add_snow_clearing(24.2, 27.6, amp=0.075, spin_down_end=True)
    add_soft_chime(26.2, [77, 72], spacing_s=0.15, amp=0.10)  # polite descending F5 -> C5 safety tone

    # 6. Deep snow heavy drift torque clearing
    add_snow_clearing(29.7, 34.6, amp=0.092)

    # 7. 360° 4-camera subtle optical focus chime
    add_soft_chime(35.1, [81], spacing_s=0.1, amp=0.065)

    # 8. Indoor Campus Hall quiet refined vacuum airflow
    add_indoor_vacuum(43.1, 50.1, amp=0.070)

    return add_stereo_reverb(buf, wet=0.18, decay=0.40)


def generate_showcase_wav(out_wav: Path, duration_s: float = 56.0) -> Path:
    print(f"[audio] Synthesizing {duration_s:.2f}s studio stereo score + synced robotics foley ({SR} Hz)...")
    pad = synth_analog_pad(duration_s)
    bass = synth_sub_bass(duration_s)
    arp = synth_minimal_pluck_arp(duration_s)
    perc = synth_minimal_percussion(duration_s)
    foley = synth_synced_foley(duration_s)

    mix = pad + bass + arp + perc + foley
    # Clean DC/sub-rumble high-pass at 26 Hz
    mix = butter_filter(mix, 26.0, "high", order=2)

    # Smooth intro fade-in (0.35s) and graceful resolving fade-out (2.6s -> 0.0)
    n = mix.shape[0]
    mix *= env_fade(n, 0.35, 2.60)[:, None]

    # Gentle analog bus soft-clip glue + broadcast loudness normalize (-1.0 dBFS peak)
    peak = float(np.max(np.abs(mix))) + 1e-6
    mix = np.tanh((mix / peak) * 1.18) / math.tanh(1.18)
    mix = (mix / (float(np.max(np.abs(mix))) + 1e-6)) * 0.89  # -1.0 dBFS

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), mix.astype(np.float32), SR, subtype="PCM_16")
    rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(mix ** 2))) + 1e-9)
    print(f"[audio] Saved {out_wav} ({out_wav.stat().st_size / (1024*1024):.2f} MB, RMS={rms_db:.1f} dBFS)")
    return out_wav


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    generate_showcase_wav(root / "reports" / "showcase" / "_raw" / "showcase_audio.wav", 56.0)
