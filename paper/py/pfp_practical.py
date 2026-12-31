"""Practical properties of the engines (paper section "Practical properties").

Edge inputs and the referenced (speech-scoped) variants. Praat is parselmouth 0.4.7, used only as a black box. Every study
caches its result under the directory it is given, keyed by the engine
identities and its own inputs.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pfp_arms as A  # noqa: E402

PY_ARMS = ("R", "Cpy", "Crs-py")
PYTHON = sys.executable          # worker interpreter; under reticulate, set_python() first


def set_python(path):
    global PYTHON
    PYTHON = str(path)
_BACKEND = {"Cpy": "praatfan", "Crs-py": "praatfan_rust"}


def _run(arm, analysis, x, fs, p, extra):
    if arm == "R":
        return A.run_R(analysis, x, fs, p, extra)
    return A.run_praatfan(_BACKEND[arm], analysis, x, fs, p, extra)


def _key(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _idents(arms=PY_ARMS):
    return [A.ident(a) for a in arms]


def _pool(fun, jobs, njobs):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ[v] = "1"
    ctx = mp.get_context("spawn")
    ctx.set_executable(PYTHON)
    with ProcessPoolExecutor(njobs, mp_context=ctx) as ex:
        return list(ex.map(fun, jobs))


# ---------------------------------------------------------------------------
# edge inputs
# ---------------------------------------------------------------------------
EDGE_FS = 16000


def _tone(n, f0=150.0, amp=0.3, fs=EDGE_FS):
    t = np.arange(n) / fs
    return amp * sum(np.sin(2 * np.pi * k * f0 * t) / k for k in range(1, 6))


def edge_signals():
    """name -> (description, samples). Synthetic; 16 kHz."""
    n1 = EDGE_FS
    rng = np.random.default_rng(1)
    tone = _tone(n1)
    imp = np.zeros(n1); imp[n1 // 2] = 0.9
    nan = tone.copy(); nan[n1 // 2] = np.nan
    return {
        "empty": ("0 samples", np.zeros(0)),
        "one": ("1 sample", np.array([0.1])),
        "t10ms": ("tone, 10 ms", _tone(160)),
        "t30ms": ("tone, 30 ms", _tone(480)),
        "t50ms": ("tone, 50 ms", _tone(800)),
        "t100ms": ("tone, 100 ms", _tone(1600)),
        "zeros": ("silence (all zeros), 1 s", np.zeros(n1)),
        "dc": ("DC 0.5, 1 s", np.full(n1, 0.5)),
        "tone": ("tone, 1 s", tone),
        "tone_dc": ("tone + DC 0.5, 1 s", tone + 0.5),
        "tone_quiet": ("tone x 1e-4, 1 s", tone * 1e-4),
        "clipped": ("tone x 10 clipped at ±1, 1 s", np.clip(tone * 10, -1, 1)),
        "impulse": ("one impulse in silence, 1 s", imp),
        "noise": ("white noise 0.1, 1 s", 0.1 * rng.standard_normal(n1)),
        "nan": ("tone with one NaN sample, 1 s", nan),
    }


def write_edge_signals(dir_):
    os.makedirs(dir_, exist_ok=True)
    rows = []
    for k, (desc, x) in edge_signals().items():
        p = os.path.join(dir_, f"{k}.wav")
        if not os.path.exists(p):
            sf.write(p + ".tmp.wav", x.astype(np.float32), EDGE_FS, subtype="FLOAT")
            os.replace(p + ".tmp.wav", p)
        rows.append({"signal": k, "description": desc, "wav": p, "n": len(x)})
    # plain lists: reticulate does not convert pandas' string dtype
    return {c: [r[c] for r in rows] for c in rows[0]}


EDGE_ANALYSES = ("pitch_ac", "pitch_cc", "intensity", "hnr_ac", "hnr_cc", "formant")


def _edge_one(job):
    arm, analysis, sig, params, ceiling, wav = job
    x = sf.read(wav, dtype="float64")[0] if sf.info(wav).frames else np.zeros(0)   # the same file the pipe arms read
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df = _run(arm, analysis, x, EDGE_FS, params[analysis], {"ceiling": ceiling})
        df = df.assign(arm=arm, analysis=analysis, signal=sig, frame=np.arange(len(df)), error="")
        return df if len(df) else pd.DataFrame({"arm": [arm], "analysis": [analysis], "signal": [sig],
                                                 "frame": [-1], "error": [""]})
    except BaseException as e:  # noqa: BLE001 - the error is the result
        msg = f"{type(e).__name__}: {str(e).splitlines()[0][:120] if str(e) else ''}"
        return pd.DataFrame({"arm": [arm], "analysis": [analysis], "signal": [sig], "frame": [-1],
                             "error": [msg]})


def edge_study(params, out, dir_, ceiling=5500.0, njobs=8):
    """Every edge signal x analysis x Python arm: the frames, or the error.
    frame = -1 marks a row that carries only an error or an empty result."""
    wavs = dict(zip(*[write_edge_signals(dir_)[c] for c in ("signal", "wav")]))
    jobs = [(arm, an, sig, params, float(ceiling), wavs[sig]) for arm in PY_ARMS for an in EDGE_ANALYSES
            for sig in edge_signals()]
    key = _key(_idents(), [(j[0], j[1], j[2]) for j in jobs], {a: params[a] for a in EDGE_ANALYSES},
               ceiling, "edge2")
    path = Path(out) / f"{key}.parquet"
    if path.exists():
        return str(path)
    df = pd.concat(_isolated(jobs, njobs), ignore_index=True)
    A.write_frames(path, df, {"key": key})
    return str(path)


def _isolated(jobs, njobs):
    """Each edge job in its own interpreter, so that an engine that aborts the
    process (rather than raising) is recorded as a crash, not lost."""
    import pickle
    import subprocess
    import tempfile
    from concurrent.futures import ThreadPoolExecutor
    here = str(Path(__file__).resolve().parent)
    env = {**os.environ, "RAYON_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "PYTHONPATH": os.pathsep.join([here] + [p for p in sys.path if p])}

    def one(job):
        with tempfile.TemporaryDirectory() as d:
            jp, op = os.path.join(d, "job.pkl"), os.path.join(d, "out.pkl")
            with open(jp, "wb") as f:
                pickle.dump(job, f)
            code = ("import pickle, sys, pfp_practical as Q; j = pickle.load(open(sys.argv[1], 'rb')); "
                    "pickle.dump(Q._edge_one(j), open(sys.argv[2], 'wb'))")
            r = subprocess.run([PYTHON, "-W", "ignore", "-c", code, jp, op], env=env,
                               capture_output=True, text=True, timeout=600)
            if r.returncode == 0 and os.path.exists(op):
                with open(op, "rb") as f:
                    return pickle.load(f)
            last = (r.stderr.strip().splitlines() or [""])[-1][:120]
            return pd.DataFrame({"arm": [job[0]], "analysis": [job[1]], "signal": [job[2]], "frame": [-1],
                                 "error": [f"process crashed (exit {r.returncode}): {last}"]})
    with ThreadPoolExecutor(njobs) as ex:
        return list(ex.map(one, jobs))


# ---------------------------------------------------------------------------
# referenced variants (praatfan only; Praat has no such option)
# ---------------------------------------------------------------------------
REF_ANALYSES = ("pitch_ac", "pitch_cc", "hnr_ac", "hnr_cc")


def _ref_frames(backend, analysis, x, fs, p, referenced):
    import praatfan
    praatfan.set_backend(backend, compat="default")
    s = praatfan.Sound(x, sampling_frequency=fs)
    if analysis.startswith("pitch"):
        kw = dict(time_step=p["time_step"], pitch_floor=p["pitch_floor"], pitch_ceiling=p["pitch_ceiling"],
                  voicing_threshold=p["voicing_threshold"], silence_threshold=p["silence_threshold"],
                  octave_cost=p["octave_cost"], octave_jump_cost=p["octave_jump_cost"],
                  voiced_unvoiced_cost=p["voiced_unvoiced_cost"])
        base = "to_pitch_ac" if analysis == "pitch_ac" else "to_pitch_cc"
        o = getattr(s, base + ("_referenced" if referenced else ""))(**kw)
        return pd.DataFrame({"t": A._vals(o, "xs"), "f0": A._vals(o)})
    base = "to_harmonicity_ac" if analysis == "hnr_ac" else "to_harmonicity_cc"
    args = (p["time_step"], p["min_pitch"], p["silence_threshold"], p["periods_per_window"])
    o = getattr(s, base + ("_referenced" if referenced else ""))(*args)
    return pd.DataFrame({"t": A._vals(o, "xs"), "value": A._vals(o)})


def _ref_one(job):
    unit, wav, analyses, params = job
    import warnings
    x, fs = A.read(wav)
    out = []
    for an in analyses:
        for ref in (False, True):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                d = _ref_frames("praatfan_rust", an, x, fs, params[an], ref)
            out.append(d.assign(unit=unit, analysis=an, referenced=ref, frame=np.arange(len(d))))
    return pd.concat(out, ignore_index=True)


def referenced_study(units, wavs, params, out, njobs=8, analyses=REF_ANALYSES):
    """Plain and referenced frames (Rust backend) for each unit."""
    jobs = [(str(u), str(w), tuple(analyses), params) for u, w in zip(units, wavs)]
    key = _key(_idents(("Crs-py",)), [j[:3] for j in jobs], {a: params[a] for a in analyses}, "ref1")
    path = Path(out) / f"{key}.parquet"
    if path.exists():
        return str(path)
    df = pd.concat(_pool(_ref_one, jobs, njobs), ignore_index=True)
    A.write_frames(path, df, {"key": key})
    return str(path)
