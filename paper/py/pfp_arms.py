"""Python arms of the comparison, imported from the paper through reticulate.

  R    parselmouth 0.4.7 (Praat 6.1.38), the reference
  Cpy  praatfan, pure-Python backend (the clean-room reference implementation)

This is a module, not chunk code, for one reason: the parallel pool spawns
fresh interpreters, which must import the worker function by name. Nothing
here is run as a script.

Every unit reads its audio once (soundfile, float64) and hands the same array
to the engine. Every parameter is passed explicitly. Outputs are per-file
parquet tables in a directory keyed by the engine identity and the parameters,
so a cached unit is never recomputed, and new settings or engines get new ones. (The
sounds are not part of the key: after changing one, delete the cache.)
"""
import hashlib
import json
import multiprocessing as mp
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

# Praat arguments the praatfan interfaces do not expose; fixed at Praat's
# standard values (the clean-room engine assumes the same).
PRAAT_FIXED = {"max_candidates": 15, "very_accurate": "no",
               "subtract_mean": "yes", "extract_window": "rectangular"}


# --------------------------------------------------------------------------
# identities and cache keys
# --------------------------------------------------------------------------

def _tree_sha(pkg_dir, exts=(".py", ".so")):
    h = hashlib.sha256()
    for p in sorted(Path(pkg_dir).rglob("*")):
        if p.suffix in exts and "__pycache__" not in p.parts:
            h.update(p.relative_to(pkg_dir).as_posix().encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def ident(arm):
    if arm == "R":
        import parselmouth
        return {"arm": "R", "engine": "parselmouth " + parselmouth.VERSION,
                "praat": f"{parselmouth.PRAAT_VERSION} ({parselmouth.PRAAT_VERSION_DATE})"}
    if arm == "Cpy":
        import praatfan
        import importlib.metadata as m
        return {"arm": "Cpy", "engine": "praatfan " + m.version("praatfan") + " (pure Python)",
                "sha256": _tree_sha(Path(praatfan.__file__).parent)}
    if arm == "Crs-py":
        import praatfan_rust
        import importlib.metadata as m
        return {"arm": "Crs-py", "engine": "praatfan_rust " + m.version("praatfan_rust") + " (Python binding)",
                "sha256": _tree_sha(Path(praatfan_rust.__file__).parent)}
    raise ValueError(arm)


def cache_key(ident_, analysis, params):
    k = {"analysis": analysis, "ident": ident_, "params": params,
         "fixed": PRAAT_FIXED, "schema": 2}
    return hashlib.sha256(json.dumps(k, sort_keys=True, default=str).encode()).hexdigest()[:12]


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------

def read(wav):
    x, fs = sf.read(wav, dtype="float64")
    assert x.ndim == 1, wav
    return x, int(fs)


def write_frames(path, df, meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = pa.Table.from_pandas(df, preserve_index=False)
    t = t.replace_schema_metadata({b"pfp": json.dumps(meta, default=str).encode()})
    tmp = path.with_name(f".tmp.{os.getpid()}.{path.name}")
    pq.write_table(t, tmp)
    os.replace(tmp, path)


def _clamped(t, half, dur):
    return max(0.0, t - half), min(dur, t + half)


# --------------------------------------------------------------------------
# R: parselmouth
# --------------------------------------------------------------------------

def _parse_short_formant(path, nmax=5):
    tok = [ln.strip() for ln in open(path) if ln.strip()]
    assert tok[1] == 'Object class = "Formant 2"'
    nx, dx, x1 = int(tok[4]), float(tok[5]), float(tok[6])
    F = np.full((nx, nmax), np.nan)
    B = np.full((nx, nmax), np.nan)
    j = 8
    for i in range(nx):
        j += 1                                    # intensity
        k = int(tok[j]); j += 1
        for m in range(k):
            F[i, m] = float(tok[j]); B[i, m] = float(tok[j + 1]); j += 2
    assert j == len(tok)
    return x1 + dx * np.arange(nx), F, B


def run_R(analysis, x, fs, p, extra):
    analysis = analysis.split("@")[0]          # parameter-grid variants share the base
    import parselmouth
    from parselmouth.praat import call
    s = parselmouth.Sound(x, sampling_frequency=fs)
    if analysis == "formant":
        # parselmouth takes None, not Praat's 0, for the automatic time step
        f = s.to_formant_burg(p["time_step"] or None, int(p["max_num_formants"]), extra["ceiling"],
                              p["window_length"], p["pre_emphasis_from"])
        with tempfile.TemporaryDirectory() as d:     # full-precision values
            fp = os.path.join(d, "f.Formant")
            f.save(fp, "SHORT_TEXT")
            t, F, B = _parse_short_formant(fp)
        return pd.DataFrame({"t": t, **{f"F{k+1}": F[:, k] for k in range(5)},
                             **{f"B{k+1}": B[:, k] for k in range(5)}})
    if analysis.startswith("pitch_"):
        cmd = "To Pitch (ac)" if analysis == "pitch_ac" else "To Pitch (cc)"
        pt = call(s, cmd, p["time_step"], p["pitch_floor"], PRAAT_FIXED["max_candidates"],
                  PRAAT_FIXED["very_accurate"], p["silence_threshold"], p["voicing_threshold"],
                  p["octave_cost"], p["octave_jump_cost"], p["voiced_unvoiced_cost"],
                  p["pitch_ceiling"])
        sel = pt.selected_array
        f0 = sel["frequency"].astype(float); f0[f0 == 0] = np.nan
        return pd.DataFrame({"t": pt.xs(), "f0": f0, "strength": sel["strength"].astype(float)})
    if analysis == "intensity":
        it = call(s, "To Intensity", p["min_pitch"], p["time_step"], PRAAT_FIXED["subtract_mean"])
        return pd.DataFrame({"t": it.xs(), "value": it.values[0].astype(float)})
    if analysis in ("hnr_ac", "hnr_cc"):
        cmd = "To Harmonicity (ac)" if analysis == "hnr_ac" else "To Harmonicity (cc)"
        h = call(s, cmd, p["time_step"], p["min_pitch"], p["silence_threshold"],
                 p["periods_per_window"])
        return pd.DataFrame({"t": h.xs(), "value": h.values[0].astype(float)})
    if analysis in ("moments", "bandenergy"):
        half, dur, rows = p["window_length"] / 2, s.duration, []
        for t in extra["times"]:
            a, b = _clamped(t, half, dur)
            part = call(s, "Extract part", a, b, PRAAT_FIXED["extract_window"], 1.0, "no")
            sp = call(part, "To Spectrum", "yes")
            if analysis == "moments":
                rows.append([t] + [call(sp, q, p["power"]) for q in (
                    "Get centre of gravity", "Get standard deviation", "Get skewness", "Get kurtosis")])
            else:
                rows.append([t] + [call(sp, "Get band energy", lo, hi) for lo, hi in p["bands"]])
        cols = (["t", "cog", "sd", "skew", "kurt"] if analysis == "moments"
                else ["t"] + [f"be_{int(lo)}_{int(hi)}" for lo, hi in p["bands"]])
        return pd.DataFrame(rows, columns=cols)
    if analysis == "spectrogram":
        g = call(s, "To Spectrogram", p["window_length"], p["max_frequency"], p["time_step"],
                 p["frequency_step"], "Gaussian")
        v = np.asarray(g.values)                      # (n_freqs, n_times)
        df = pd.DataFrame(v.T, columns=[f"p{i:03d}" for i in range(v.shape[0])])
        df.insert(0, "t", g.xs())
        return df
    raise ValueError(analysis)


# --------------------------------------------------------------------------
# Cpy: praatfan, pure-Python backend
# --------------------------------------------------------------------------

def _vals(o, name="values"):
    v = getattr(o, name)
    return np.asarray(v() if callable(v) else v, dtype=float)


def run_Cpy(analysis, x, fs, p, extra):
    return run_praatfan("praatfan", analysis, x, fs, p, extra)


def run_praatfan(backend, analysis, x, fs, p, extra):
    """One analysis with a praatfan Python backend ("praatfan": pure Python,
    the Cpy arm; "praatfan_rust": the Rust core through its binding)."""
    analysis = analysis.split("@")[0]          # parameter-grid variants share the base
    import praatfan
    praatfan.set_backend(backend, compat="default")     # whatever a configuration file says
    s = praatfan.Sound(x, sampling_frequency=fs)
    assert s.backend == backend, s.backend
    if analysis == "formant":
        f = s.to_formant_burg(p["time_step"], int(p["max_num_formants"]), extra["ceiling"],
                              p["window_length"], p["pre_emphasis_from"])
        return pd.DataFrame({"t": _vals(f, "xs"),
                             **{f"F{k}": np.asarray(f.formant_values(k), float) for k in range(1, 6)},
                             **{f"B{k}": np.asarray(f.bandwidth_values(k), float) for k in range(1, 6)}})
    if analysis.startswith("pitch_"):
        fun = s.to_pitch_ac if analysis == "pitch_ac" else s.to_pitch_cc
        pt = fun(time_step=p["time_step"], pitch_floor=p["pitch_floor"],
                 pitch_ceiling=p["pitch_ceiling"], voicing_threshold=p["voicing_threshold"],
                 silence_threshold=p["silence_threshold"], octave_cost=p["octave_cost"],
                 octave_jump_cost=p["octave_jump_cost"],
                 voiced_unvoiced_cost=p["voiced_unvoiced_cost"])
        return pd.DataFrame({"t": _vals(pt, "xs"), "f0": _vals(pt), "strength": _vals(pt, "strengths")})
    if analysis == "intensity":
        it = s.to_intensity(p["min_pitch"], p["time_step"])
        return pd.DataFrame({"t": _vals(it, "xs"), "value": _vals(it)})
    if analysis in ("hnr_ac", "hnr_cc"):
        fun = s.to_harmonicity_ac if analysis == "hnr_ac" else s.to_harmonicity_cc
        h = fun(p["time_step"], p["min_pitch"], p["silence_threshold"], p["periods_per_window"])
        return pd.DataFrame({"t": _vals(h, "xs"), "value": _vals(h)})
    if analysis in ("moments", "bandenergy"):
        half, dur, rows = p["window_length"] / 2, s.duration, []
        for t in extra["times"]:
            a, b = _clamped(t, half, dur)
            sp = s.extract_part(a, b).to_spectrum(True)
            if analysis == "moments":
                pw = p["power"]
                rows.append([t, sp.get_center_of_gravity(pw), sp.get_standard_deviation(pw),
                             sp.get_skewness(pw), sp.get_kurtosis(pw)])
            else:
                rows.append([t] + [sp.get_band_energy(lo, hi) for lo, hi in p["bands"]])
        cols = (["t", "cog", "sd", "skew", "kurt"] if analysis == "moments"
                else ["t"] + [f"be_{int(lo)}_{int(hi)}" for lo, hi in p["bands"]])
        return pd.DataFrame(rows, columns=cols)
    if analysis == "spectrogram":
        g = s.to_spectrogram(p["window_length"], p["max_frequency"], p["time_step"],
                             p["frequency_step"])
        v = _vals(g)
        if v.shape[0] != len(_vals(g, "xs")):          # make it (n_times, n_freqs)
            v = v.T
        df = pd.DataFrame(v, columns=[f"p{i:03d}" for i in range(v.shape[1])])
        df.insert(0, "t", _vals(g, "xs"))
        return df
    raise ValueError(analysis)


ARMS = {"R": run_R, "Cpy": run_Cpy}


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------

def _one(job):
    """Worker: one (arm, analysis, file). Threads capped by the parent."""
    arm, analysis, wav, out, params, extra, meta = job
    x, fs = read(wav)
    df = ARMS[arm](analysis, x, fs, params, extra)
    write_frames(out, df, {**meta, "sr": fs})
    return out


def run(arm, analysis, jobs, params, cache_root, python, njobs=8, times=None):
    """jobs: DataFrame with corpus, utt, sr, wav, ceiling; times: optional dict
    "corpus/utt" -> list of analysis times (moments, band energy).
    Returns (directory template with '{cell}', number computed)."""
    jobs = pd.DataFrame(jobs)
    idn = ident(arm)
    key = cache_key(idn, analysis, params)
    tpl = str(Path(cache_root) / analysis / "{cell}" / arm / key)
    todo = []
    for j in jobs.itertuples(index=False):
        out = Path(tpl.replace("{cell}", f"{j.corpus}_{int(j.sr)}")) / f"{j.utt}.parquet"
        if out.exists():
            continue
        extra = {}
        if "ceiling" in jobs.columns:
            extra["ceiling"] = float(j.ceiling)
        if times is not None:
            extra["times"] = [float(t) for t in np.atleast_1d(times[f"{j.corpus}/{j.utt}"])]
        meta = {**idn, "analysis": analysis, "corpus": j.corpus, "utt": j.utt,
                "params": params, "fixed": PRAAT_FIXED, **{k: v for k, v in extra.items() if k != "times"}}
        todo.append((arm, analysis, j.wav, str(out), params, extra, meta))
    if not todo:
        return tpl, 0
    todo.sort(key=lambda j: -os.path.getsize(j[2]))     # long files first
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ[v] = "1"
    if njobs <= 1:
        for j in todo:
            _one(j)
    else:
        ctx = mp.get_context("spawn")
        ctx.set_executable(python)                  # reticulate's sys.executable may be R
        here = str(Path(__file__).resolve().parent)
        if here not in sys.path:
            sys.path.insert(0, here)
        with ProcessPoolExecutor(njobs, mp_context=ctx) as ex:
            list(ex.map(_one, todo, chunksize=1))
    return tpl, len(todo)


# --------------------------------------------------------------------------
# resampling with each engine's own function
# --------------------------------------------------------------------------

RS_ARMS = ("Cpy", "Crs-py")


def _resampled(arm, x, fs, to):
    if arm == "R":
        import parselmouth
        return np.asarray(parselmouth.Sound(x, sampling_frequency=fs).resample(to).values[0], float)
    import praatfan
    backend = {"Cpy": "praatfan", "Crs-py": "praatfan_rust"}[arm]
    praatfan.set_backend(backend, compat="default")
    s = praatfan.Sound(x, sampling_frequency=fs)
    assert s.backend == backend, s.backend
    return np.ravel(_vals(s.resample(to)))


def _snr(r, d):
    num, den = float(np.sum(r * r)), float(np.sum(d * d))
    return np.inf if den == 0 else 10 * np.log10(num / den)


def write_clicks(srcs, dsts, at, width, k):
    """Replace samples at..at+width-1 by +-k x peak (alternating), as float32."""
    for src, d in zip(np.atleast_1d(srcs), np.atleast_1d(dsts)):
        if os.path.exists(d):
            continue
        x, fs = read(src)
        peak = np.max(np.abs(x))
        at_, w = int(at), int(width)
        x[at_:at_ + w] = k * peak * np.where(np.arange(w) % 2 == 0, 1.0, -1.0)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        tmp = d + ".tmp.wav"
        sf.write(tmp, x, fs, subtype="FLOAT")
        os.replace(tmp, d)


# ---- resampling against analytic truth (E7) ---------------------------------
# A sum of sines with known frequencies, amplitudes and phases, sampled at fs
# (sample n at (n + 0.5) / fs), is resampled by each engine to `to`. Every
# output is placed on the centred time axis t_k = x1 + k / to with
# x1 = (n_in / fs - (n_out - 1) / to) / 2 (Praat's own x1 for its output is
# recorded and checked against this). Truth at t_k is the components below the
# new Nyquist; components above it (set "stop") should be removed.
RT_SETS = {"pass": (0.02, 0.80), "edge": (0.80, 0.95), "top": (0.95, 0.995), "stop": (1.05, 1.50)}


def _truth_signal(fs, to, kind, seed, dur=1.0, ncomp=20):
    rng = np.random.default_rng(seed)
    nyq = min(fs, to) / 2
    lo, hi = RT_SETS[kind]
    hi_hz = min(hi * nyq, 0.995 * fs / 2)
    grid = np.arange(lo * nyq, hi_hz, 5.0)          # >= 5 Hz apart: well resolved in 1 s
    assert len(grid), (fs, to, kind)
    f = np.sort(rng.choice(grid, size=min(ncomp, len(grid)), replace=False))
    a = np.full(len(f), 1 / np.sqrt(len(f)))
    ph = rng.uniform(0, 2 * np.pi, len(f))
    n = int(round(dur * fs)) + int(rng.integers(1, 1000))   # n * to / fs mostly not an integer
    t = (np.arange(n) + 0.5) / fs
    x = (a[:, None] * np.sin(2 * np.pi * f[:, None] * t + ph[:, None])).sum(0)
    return x, f, a, ph


def _resampled_x1(arm, x, fs, to):
    y = _resampled(arm, x, fs, to)
    x1_praat = np.nan
    if arm == "R":
        import parselmouth
        x1_praat = float(parselmouth.Sound(x, sampling_frequency=fs).resample(to).x1)
    return y, x1_praat


def _truth_fit(y, t, f, a, ph, e):
    """SNR against the truth on time axis t, and per-component gain / delay."""
    ti, yi = t[e:-e], y[e:-e]
    truth = (a[:, None] * np.sin(2 * np.pi * f[:, None] * ti + ph[:, None])).sum(0)
    M = np.hstack([np.sin(2 * np.pi * f[None, :] * ti[:, None]), np.cos(2 * np.pi * f[None, :] * ti[:, None])])
    c = np.linalg.lstsq(M, yi, rcond=None)[0]
    r = (c[:len(f)] + 1j * c[len(f):]) / (a * np.exp(1j * ph))
    return _snr(truth, yi - truth), float(np.max(np.abs(20 * np.log10(np.abs(r))))), \
        float(np.median(-np.angle(r) / (2 * np.pi * f)))


def _truth_one(job):
    """Two time axes for every output: 'centred' (x1 = (n_in/fs - (n_out-1)/to)/2,
    which is Praat's own x1) and 'start' (x1 = 0.5/to, the first sample half a
    period after time 0, as for a sound read from a file)."""
    fs, to, kind, seed, edge = job
    x, f, a, ph = _truth_signal(fs, to, kind, seed)
    e = int(round(edge * to))
    rows = []
    for arm in ("R",) + RS_ARMS:
        y, x1p = _resampled_x1(arm, x, fs, to)
        x1c = (len(x) / fs - (len(y) - 1) / to) / 2
        for axis, x1 in (("centred", x1c), ("start", 0.5 / to)):
            t = x1 + np.arange(len(y)) / to
            row = {"fs": fs, "to": to, "set": kind, "seed": seed, "arm": arm, "axis": axis, "n_in": len(x),
                   "n": len(y), "x1_err": (x1p - x1c) if arm == "R" else np.nan,
                   "snr": np.nan, "delay": np.nan, "gain_db_max": np.nan, "leak_db": np.nan}
            if kind == "stop":
                row["leak_db"] = 10 * np.log10(np.mean(y[e:-e] ** 2) / np.mean(x ** 2))
            else:
                snr, g, d = _truth_fit(y, t, f, a, ph, e)
                row.update(snr=snr, gain_db_max=g, delay=d * to)   # output samples, + = late
            rows.append(row)
    return rows


def _set_ok(fs, to, k):
    nyq = min(fs, to) / 2
    return RT_SETS[k][0] * nyq + 5 < min(RT_SETS[k][1] * nyq, 0.995 * fs / 2)


def resample_truth(fss, tos, out, seeds=10, edge=0.02, python=None, njobs=8):
    """Each (fs, to) pair x signal set x seed; see RT_SETS. Cached."""
    jobs = [(float(fs), float(to), k, int(s), float(edge)) for fs, to in zip(np.atleast_1d(fss), np.atleast_1d(tos))
            for k in RT_SETS if _set_ok(fs, to, k) for s in range(int(seeds))]
    key = hashlib.sha256(json.dumps({"ident": [ident(a) for a in ("R",) + RS_ARMS], "jobs": jobs,
                                     "sets": RT_SETS, "schema": 2}, sort_keys=True).encode()).hexdigest()[:12]
    path = Path(out) / f"{key}.parquet"
    if path.exists():
        return str(path)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ[v] = "1"
    ctx = mp.get_context("spawn")
    if python:
        ctx.set_executable(python)
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    with ProcessPoolExecutor(njobs, mp_context=ctx) as ex:     # ex.map keeps the order of jobs
        rows = [r for rr in ex.map(_truth_one, jobs, chunksize=2) for r in rr]
    write_frames(path, pd.DataFrame(rows), {"key": key})
    return str(path)


def to_rate_float(srcs, dsts, to):
    """Any rate -> `to` Hz with one neutral resampler (scipy resample_poly),
    stored as 32-bit float WAV, so that all arms read the same samples."""
    from scipy.signal import resample_poly
    from math import gcd
    for src, dst in zip(np.atleast_1d(srcs), np.atleast_1d(dsts)):
        if os.path.exists(dst):
            continue
        x, fs = read(src)
        g = gcd(int(to), fs)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".tmp.wav"
        sf.write(tmp, resample_poly(x, int(to) // g, fs // g), int(to), subtype="FLOAT")
        os.replace(tmp, dst)


def write_list(srcs, lengths, dst_list, dst_chunks, tail=0):
    """Join words (each cut to its given length, in samples) into one sound, and
    write each stretch of it on its own: PCM16, sample-identical pieces. The
    list ends with `tail` more samples (the start of the first word again), and
    each piece runs `tail` samples into what follows it, so that all lengths
    are equal modulo the frame lattice without falling on a rounding tie."""
    srcs, lengths, dst_chunks = (list(np.atleast_1d(v)) for v in (srcs, lengths, dst_chunks))
    if all(os.path.exists(d) for d in [dst_list] + dst_chunks):
        return
    parts, rates = [], set()
    for s, n in zip(srcs, lengths):
        x, fs = sf.read(s, dtype="int16")
        parts.append(x[:int(n)]); rates.add(fs)
    assert len(rates) == 1
    tail = int(tail)
    whole = np.concatenate(parts + [parts[0][:tail]])
    o = np.cumsum([0] + [len(x) for x in parts])
    pieces = [whole[a:b + tail] for a, b in zip(o[:-1], o[1:])]
    for d, x in zip([dst_list] + dst_chunks, [whole] + pieces):
        os.makedirs(os.path.dirname(d), exist_ok=True)
        sf.write(d + ".tmp.wav", x, fs, subtype="PCM_16")
        os.replace(d + ".tmp.wav", d)
