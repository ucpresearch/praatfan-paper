"""Do the same recordings give the same numbers on every computer?

Runs each program over the paper's 350 words and saves every value, to be
compared bit for bit with the same run elsewhere (scripts/machine_compare.py).
Also evaluates the system's C math functions (through Python's math module)
on fixed inputs: these are what a program gets when it asks the operating
system for a logarithm.

    python machine_identity.py WORD_DIR OUT.npz [--libm-only] [--only=rust,praat]
                               [--every=10] [--pause=2]

Programs: rust, python, gpl, praat. The pure-Python one takes most of the time.
On a small or hot computer: --every=10 takes every tenth word, --pause=2 rests two
seconds after each word, and RAYON_NUM_THREADS=1 keeps the Rust engine on one core.
"""
import glob
import math
import os
import platform
import random
import sys
import time

word_dir, out = sys.argv[1], sys.argv[2]
libm_only = "--libm-only" in sys.argv


def system_math():
    """200,000 values of each function, as hexadecimal floats (exact)."""
    random.seed(20261219)
    inputs = [random.uniform(1e-3, 50) for _ in range(200000)]
    functions = {
        "log": math.log, "log10": math.log10, "exp": math.exp,
        "sin": math.sin, "cos": math.cos,
        "pow": lambda x: math.pow(x, 1.7), "atan2": lambda x: math.atan2(x, 3.3),
    }
    return {name: [f(x) for x in inputs] for name, f in functions.items()}


print(platform.machine(), platform.libc_ver(), platform.python_version(),
      os.environ.get("GLIBC_TUNABLES", ""))

if libm_only:
    ## No numpy in the oldest images: write text instead
    with open(out, "w") as handle:
        for name, values in system_math().items():
            handle.write(name + " " + " ".join(v.hex() for v in values) + "\n")
    sys.exit()

import numpy as np
import soundfile

results = {"libm/" + name: np.array(v) for name, v in system_math().items()}


def praat(samples, rate):
    import parselmouth
    sound = parselmouth.Sound(samples, rate)
    formant = sound.to_formant_burg(time_step=0.01)
    return {
        "pitch": sound.to_pitch_ac().selected_array["frequency"],
        "pitch_cc": sound.to_pitch_cc().selected_array["frequency"],
        "formant": np.array([[formant.get_value_at_time(k, t) for t in formant.ts()] for k in (1, 2, 3)]),
        "intensity": sound.to_intensity().values[0],
        "hnr_ac": sound.to_harmonicity_ac().values[0],
        "hnr_cc": sound.to_harmonicity_cc().values[0],
    }


def praatfan(backend):
    def run(samples, rate):
        from praatfan import Sound, set_backend
        set_backend(backend)
        sound = Sound(samples, sampling_frequency=rate)
        formant = sound.to_formant_burg(time_step=0.01)
        return {
            "pitch": sound.to_pitch_ac().values(),
            "pitch_cc": sound.to_pitch_cc().values(),
            "formant": np.array([formant.formant_values(k) for k in (1, 2, 3)]),
            "intensity": sound.to_intensity().values(),
            "hnr_ac": sound.to_harmonicity_ac().values(),
            "hnr_cc": sound.to_harmonicity_cc().values(),
        }
    return run


programs = {"rust": praatfan("praatfan_rust"), "python": praatfan("praatfan"),
            "gpl": praatfan("praatfan_gpl"), "praat": praat}
for argument in sys.argv:
    if argument.startswith("--only="):
        programs = {name: programs[name] for name in argument[7:].split(",")}
words = sorted(glob.glob(os.path.join(word_dir, "*/*.flac")))
assert len(words) == 350, len(words)
every, pause = 1, 0.0
for argument in sys.argv:
    if argument.startswith("--every="):
        every = int(argument[8:])
    if argument.startswith("--pause="):
        pause = float(argument[8:])
words = words[::every]
for name, run in programs.items():
    try:
        for path in words:
            samples, rate = soundfile.read(path, dtype="float64")
            for analysis, values in run(samples, rate).items():
                key = f"{name}/{analysis}/{os.path.basename(path)[:-5]}"
                results[key] = np.asarray(values, dtype="float64")
            time.sleep(pause)
    except ImportError as error:
        print("skipped", name, error)
        continue
    print("done", name, flush=True)
np.savez_compressed(out, **results)
