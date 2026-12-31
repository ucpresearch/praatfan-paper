"""Does the WebAssembly build give the numbers of the native Rust engine?

Compares it, bit for bit, with a run saved by machine_identity.py. Needs
pip install "praatfan[wasm]==0.2.0" soundfile.

    python machine_wasm.py WORD_DIR RUN.npz
"""
import glob, os, platform, sys, numpy as np, soundfile
from praatfan import Sound, set_backend
base = np.load(sys.argv[2]); bad = {}; n = silent = 0
set_backend("praatfan_wasm")
for path in sorted(glob.glob(sys.argv[1] + "/*/*.flac")):
    x, r = soundfile.read(path, dtype="float64"); s = Sound(x, sampling_frequency=r)
    if n == 0: print(platform.machine(), type(s))
    f = s.to_formant_burg(time_step=0.01)
    got = {"pitch": s.to_pitch_ac().values(), "pitch_cc": s.to_pitch_cc().values(),
           "formant": np.array([f.formant_values(k) for k in (1, 2, 3)]), "intensity": s.to_intensity().values(),
           "hnr_ac": s.to_harmonicity_ac().values(), "hnr_cc": s.to_harmonicity_cc().values()}
    for a, v in got.items():
        b = base[f"rust/{a}/{os.path.basename(path)[:-5]}"]; v = np.asarray(v, float)
        ## Digital silence: -inf natively, missing (nan) here, because JSON has no infinity
        silent += int((np.isneginf(b) & np.isnan(v)).sum()) if v.shape == b.shape else 0
        ok = v.shape == b.shape and bool(np.all((v == b) | (~np.isfinite(v) & ~np.isfinite(b))))
        bad.setdefault(a, 0); bad[a] += not ok
    n += 1
print(n, "words; words with any difference:", bad)
print("frames of digital silence given as missing instead of -inf:", silent)
