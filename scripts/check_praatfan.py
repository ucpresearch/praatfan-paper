#!/usr/bin/env python3
"""Run Praat and praatfan on your own sound file and see where they agree.

This is a small "see for yourself" tool to go with the praatfan paper. It runs
the same analyses, with the same settings, through three engines:

  Praat          the reference, through parselmouth (Praat 6.1.38 in
                 parselmouth 0.4.7)
  praatfan       the clean-room, MIT-licensed engine (Rust core)
  praatfan-gpl   the GPL engine, which follows Praat closely

For each analysis it compares every frame with Praat's and prints a table.
It does not replace the paper, which does the same on many files and explains
the differences; it lets you check the claims on your own recordings.

Install (any recent Python 3):

    pip install praat-parselmouth==0.4.7 praatfan praatfan-rust praatfan-gpl

Run:

    python check_praatfan.py my_recording.wav

The file must be mono (one channel). WAV, FLAC, AIFF and MP3 files all work: every engine
gets the samples that Praat reads, so that only the analyses are compared.

What to expect: praatfan-gpl follows Praat and should agree with it to rounding
error. praatfan aims at sound acoustic signal processing, not at reproducing
Praat's values exactly, so it differs from Praat by design in places; the
paper describes each difference. If you need Praat's own values, use
praatfan-gpl (or Praat itself).

Reading the table:

  frames     frames compared (both engines produce the same time grid)
  mismatch   frames that are defined in one engine and not the other
             (voiced vs unvoiced for pitch, a formant present vs absent, ...)
  within     share of the remaining frames whose values agree within the
             tolerance shown (the tolerances used in the paper)
  max diff   largest difference on those frames

As in the paper, formants are compared only on the frames Praat's pitch (ac)
calls voiced: in silence, Burg's method finds "formants" in noise, and tiny
numerical differences there can move them by hundreds of Hz. An HNR of -200 dB
is Praat's mark for a frame it treats as silent, so it counts as "no value".

Every analysis uses Praat's standard settings (the SETTINGS dictionary below);
change them there and all three engines follow.
"""

import argparse
import sys
import warnings
from importlib.metadata import version

import numpy as np
import parselmouth
import praatfan


# ---------------------------------------------------------------------------
# Settings: Praat's defaults, passed unchanged to every engine
# ---------------------------------------------------------------------------

SETTINGS = {
    "pitch": dict(time_step=0.0, pitch_floor=75.0, pitch_ceiling=600.0,
                  silence_threshold=0.03, voicing_threshold=0.45, octave_cost=0.01,
                  octave_jump_cost=0.35, voiced_unvoiced_cost=0.14),
    "intensity": dict(minimum_pitch=100.0, time_step=0.0, subtract_mean=True),
    "formants": dict(time_step=0.0, max_number_of_formants=5, maximum_formant=5500.0,
                     window_length=0.025, pre_emphasis_from=50.0),
    "hnr_ac": dict(time_step=0.01, minimum_pitch=75.0, silence_threshold=0.1,
                   periods_per_window=4.5),
    "hnr_cc": dict(time_step=0.01, minimum_pitch=75.0, silence_threshold=0.1,
                   periods_per_window=1.0),
    "spectrum": dict(power=2.0, band=(0.0, 1000.0)),
}

ENGINES = ["Praat", "praatfan", "praatfan-gpl"]


# ---------------------------------------------------------------------------
# Loading the file in each engine
# ---------------------------------------------------------------------------

def load(engine, praat_sound, compat=False):
    """Return the sound, as read by Praat, as a Sound object of one engine.

    Praat is called through parselmouth directly. The two praatfan engines are
    called through praatfan's common interface, which picks the engine with
    set_backend(); the assert makes sure the requested one is used.
    """
    if engine == "Praat":
        return praat_sound
    backend = {"praatfan": "praatfan_rust", "praatfan-gpl": "praatfan_gpl"}[engine]
    mode = ("praat" if compat else "default") if engine == "praatfan" else None
    praatfan.set_backend(backend, compat=mode)       # explicit, so a config file cannot change it
    sound = praatfan.Sound(praat_sound.values[0], sampling_frequency=praat_sound.sampling_frequency)
    assert sound.backend == backend, f"asked for {backend}, got {sound.backend}"
    return sound


# ---------------------------------------------------------------------------
# One function per analysis. Each takes an engine name and its Sound, and
# returns {measure: (frame times, values)}, with NaN where a frame has no value.
# ---------------------------------------------------------------------------

def pitch(engine, sound, method="ac"):
    """F0 in Hz; NaN on unvoiced frames."""
    s = SETTINGS["pitch"]
    if engine == "Praat":
        fun = sound.to_pitch_ac if method == "ac" else sound.to_pitch_cc
        p = fun(time_step=s["time_step"] or None, pitch_floor=s["pitch_floor"],
                pitch_ceiling=s["pitch_ceiling"], silence_threshold=s["silence_threshold"],
                voicing_threshold=s["voicing_threshold"], octave_cost=s["octave_cost"],
                octave_jump_cost=s["octave_jump_cost"],
                voiced_unvoiced_cost=s["voiced_unvoiced_cost"])
        f0 = p.selected_array["frequency"].astype(float)
        f0[f0 == 0] = np.nan                      # Praat writes 0 for unvoiced
        return {"F0": (p.xs(), f0)}
    fun = sound.to_pitch_ac if method == "ac" else sound.to_pitch_cc
    p = fun(**s)
    return {"F0": (np.asarray(p.xs()), np.asarray(p.values(), float))}


def intensity(engine, sound):
    """Intensity in dB."""
    s = SETTINGS["intensity"]
    if engine == "Praat":
        it = sound.to_intensity(minimum_pitch=s["minimum_pitch"],
                                time_step=s["time_step"] or None,
                                subtract_mean=s["subtract_mean"])
        return {"intensity": (it.xs(), it.values[0].astype(float))}
    it = sound.to_intensity(**s)
    return {"intensity": (np.asarray(it.xs()), np.asarray(it.values(), float))}


def formants(engine, sound):
    """F1-F3 in Hz (Burg); NaN where a frame has fewer formants."""
    s = SETTINGS["formants"]
    if engine == "Praat":
        f = sound.to_formant_burg(time_step=s["time_step"] or None,
                                  max_number_of_formants=s["max_number_of_formants"],
                                  maximum_formant=s["maximum_formant"],
                                  window_length=s["window_length"],
                                  pre_emphasis_from=s["pre_emphasis_from"])
        t = f.xs()
        return {f"F{k}": (t, np.array([f.get_value_at_time(k, x) for x in t], float))
                for k in (1, 2, 3)}
    f = sound.to_formant_burg(**s)
    t = np.asarray(f.xs())
    return {f"F{k}": (t, np.asarray(f.formant_values(k), float)) for k in (1, 2, 3)}


def harmonicity(engine, sound, method="cc"):
    """Harmonics-to-noise ratio in dB (-200 dB marks frames Praat treats as silent)."""
    s = SETTINGS[f"hnr_{method}"]
    fun = sound.to_harmonicity_ac if method == "ac" else sound.to_harmonicity_cc
    h = fun(**s)
    if engine == "Praat":
        t, v = h.xs(), h.values[0].astype(float)
    else:
        t, v = np.asarray(h.xs()), np.asarray(h.values(), float)
    v[v == -200] = np.nan                         # Praat's mark for silent frames
    return {"HNR": (t, v)}


def spectrum(engine, sound):
    """Whole-file spectrum: centre of gravity, SD, skewness, kurtosis, band energy.

    These are single numbers, not frames; each is compared as one value.
    """
    s = SETTINGS["spectrum"]
    sp = sound.to_spectrum(fast=True)
    pw = s["power"]
    vals = {"centre of gravity": sp.get_center_of_gravity(pw),
            "SD": sp.get_standard_deviation(pw),
            "skewness": sp.get_skewness(pw),
            "kurtosis": sp.get_kurtosis(pw),
            "energy %g-%g Hz" % s["band"]: sp.get_band_energy(*s["band"])}
    return {k: (np.array([0.0]), np.array([v], float)) for k, v in vals.items()}


# name shown, function, unit, tolerance, difference ("abs": |a - b|,
# "cent": 1200 |log2(a / b)|, "rel": |a - b| / |b|), voiced frames only
ANALYSES = [
    ("pitch (ac)",  lambda e, s: pitch(e, s, "ac"),       "cent", 1.0,  "cent", False),
    ("pitch (cc)",  lambda e, s: pitch(e, s, "cc"),       "cent", 1.0,  "cent", False),
    ("intensity",   intensity,                            "dB",   0.01, "abs",  False),
    ("formants",    formants,                             "Hz",   1.0,  "abs",  True),
    ("HNR (ac)",    lambda e, s: harmonicity(e, s, "ac"), "dB",   0.1,  "abs",  False),
    ("HNR (cc)",    lambda e, s: harmonicity(e, s, "cc"), "dB",   0.1,  "abs",  False),
    ("spectrum",    spectrum,                             "rel",  1e-9, "rel",  False),
]


def praat_voiced(sound):
    """A function telling, for frame times, whether Praat's pitch (ac) calls
    the nearest pitch frame voiced."""
    t, f0 = pitch("Praat", sound, "ac")["F0"]
    def voiced(times):
        i = np.clip(np.searchsorted(t, times), 1, len(t) - 1)
        i -= (times - t[i - 1]) < (t[i] - times)          # nearest frame
        return np.isfinite(f0[i])
    return voiced


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def compare(ref, other, kind, tol, keep=None):
    """Compare one engine's (times, values) with Praat's, frame by frame,
    on the frames where keep(times) is true (all frames if keep is None)."""
    (t0, a), (t1, b) = ref, other
    if len(t0) != len(t1) or np.max(np.abs(t0 - t1), initial=0) > 1e-9:
        return {"grid": False, "frames": f"{len(t1)} vs {len(t0)}"}
    if keep is not None:
        k = keep(t0)
        t0, a, b = t0[k], a[k], b[k]
    defined_a, defined_b = np.isfinite(a), np.isfinite(b)
    both = defined_a & defined_b
    if kind == "cent":
        d = 1200 * np.abs(np.log2(b[both] / a[both]))
    elif kind == "rel":
        d = np.abs(b[both] - a[both]) / np.maximum(np.abs(a[both]), 1e-300)
    else:
        d = np.abs(b[both] - a[both])
    return {"grid": True, "frames": len(t0),
            "mismatch": int(np.sum(defined_a != defined_b)),
            "within": float(np.mean(d <= tol)) if d.size else float("nan"),
            "max": float(d.max()) if d.size else float("nan")}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("file", help="mono sound file (WAV, FLAC, ...)")
    ap.add_argument("--compat", action="store_true",
                    help=argparse.SUPPRESS)          # praatfan's optional compat="praat" mode
    args = ap.parse_args()
    warnings.simplefilter("ignore", praatfan.CompatIgnoredWarning)

    try:
        ref = parselmouth.Sound(args.file)
    except parselmouth.PraatError as error:
        sys.exit(f"Praat cannot open {args.file}: {str(error).splitlines()[0]}")
    if ref.n_channels != 1:
        sys.exit(f"{args.file} has {ref.n_channels} channels. This tool compares mono files only: "
                 "save one channel as a file of its own, and run it on that.")
    sounds = {e: load(e, ref, args.compat) for e in ENGINES}
    print(f"{args.file}: {ref.sampling_frequency:g} Hz, {ref.duration:.2f} s")
    print(f"Praat {parselmouth.PRAAT_VERSION} (parselmouth {parselmouth.VERSION}); "
          f"praatfan {version('praatfan')}, Rust engine {version('praatfan-rust')}"
          f"{' with compat=praat' if args.compat else ''}; "
          f"praatfan-gpl {version('praatfan-gpl')}\n")

    try:
        results = {name: {e: fun(e, sounds[e]) for e in ENGINES} for name, fun, *_ in ANALYSES}
        voiced = praat_voiced(ref)
    except parselmouth.PraatError as error:
        sys.exit(f"Praat cannot analyze this sound (is it too short?): {str(error).splitlines()[0]}")
    head = f"{'analysis':<11} {'measure':<20} {'engine':<13} {'frames':>7} {'mismatch':>8} {'within':>16} {'max diff':>10}"
    print(head)
    print("-" * len(head))
    worst = {}
    for name, _, unit, tol, kind, voiced_only in ANALYSES:
        out = results[name]
        for measure in out["Praat"]:
            for e in ENGINES[1:]:
                r = compare(out["Praat"][measure], out[e][measure], kind, tol,
                            voiced if voiced_only else None)
                label = f"{tol:g} {unit}"
                if not r["grid"]:
                    print(f"{name:<11} {measure:<20} {e:<13} {r['frames']:>7}  different frame times")
                    worst[e] = worst.get(e, 0) + 1
                    continue
                ok = r["mismatch"] == 0 and not r["within"] < 1
                worst[e] = worst.get(e, 0) + (not ok)
                within = "-" if np.isnan(r["within"]) else f"{100 * r['within']:.2f}%"
                print(f"{name:<11} {measure:<20} {e:<13} {r['frames']:>7} {r['mismatch']:>8} "
                      f"{within + ' ≤ ' + label:>16} {r['max']:>10.3g}")
    print()
    for e in ENGINES[1:]:
        n = worst.get(e, 0)
        print(f"{e}: " + ("every measure agrees with Praat within tolerance." if n == 0 else
                          f"{n} measure(s) differ from Praat beyond the tolerance shown."))
    if worst.get("praatfan", 0) and not args.compat:
        print("\npraatfan aims at sound signal processing, not at Praat's exact values; the paper\n"
              "describes each difference. For Praat's own values, use praatfan-gpl or Praat.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
