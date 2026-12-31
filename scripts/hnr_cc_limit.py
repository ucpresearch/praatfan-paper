"""What HNR (cc) does when Praatfan's 600 Hz limit is changed.

Praatfan looks for periods up to a pitch of 600 Hz in HNR (cc), and Praat up to
half the sample rate. The limit is not a setting, so this script changes that one
number inside the pure-Python backend (same figures as the Rust engine) and leaves
everything else alone. Praat's side is its output only, through parselmouth.

Writes results/hnr_cc_limit.csv: per limit and voicing (nearest Praat pitch (ac)
frame voiced), the frames, those with a value in one program only, the median and
95% of the absolute differences in dB, the share over 1 dB, and the mean signed
difference (Praatfan minus Praat). limit_hz 0 stands for half the sample rate.

Also writes results/hnr_cc_limit_by_language.csv: per limit and language, the frames
with a value in both programs, the share of them that is unvoiced, and the 95%.

    ../venv/bin/python hnr_cc_limit.py      (from scripts/)
"""
import csv
import glob
import os
from multiprocessing import Pool

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import parselmouth
from parselmouth.praat import call
from praatfan import harmonicity
from praatfan.sound import Sound

here = os.path.dirname(os.path.abspath(__file__))
limits = [300, 600, 1200, 2400, 4800, 0]
original_pitch = harmonicity.sound_to_pitch


def with_limit(sound, limit):
    """Default HNR (cc), with only the highest pitch it searches replaced."""
    def pitch(*args, **settings):
        assert settings["pitch_ceiling"] == 600.0 and not settings["compat"]
        settings["pitch_ceiling"] = float(limit or 0.5 * sound.sample_rate)
        return original_pitch(*args, **settings)
    harmonicity.sound_to_pitch = pitch
    try:
        return np.array(harmonicity.sound_to_harmonicity_cc(sound).values, float)
    finally:
        harmonicity.sound_to_pitch = original_pitch


def one_word(path):
    praat_sound = parselmouth.Sound(path)
    praat = call(praat_sound, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
    praat_hnr, times = np.array(praat.values[0]), np.array(praat.xs())
    pitch = call(praat_sound, "To Pitch (ac)", 0, 75, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 600)
    nearest = np.abs(times[:, None] - np.array(pitch.xs())[None, :]).argmin(axis=1)
    voiced = pitch.selected_array["frequency"][nearest] > 0
    sound = Sound(praat_sound.values[0], praat_sound.sampling_frequency)
    unchanged = np.array(harmonicity.sound_to_harmonicity_cc(sound).values, float)
    ours = [with_limit(sound, limit) for limit in limits]
    assert all(len(x) == len(praat_hnr) for x in ours)
    assert np.array_equal(ours[limits.index(600)], unchanged, equal_nan=True)
    return np.c_[praat_hnr, voiced, np.column_stack(ours)]


if __name__ == "__main__":
    words = sorted(glob.glob(os.path.join(here, "../data/lingualibre-cc0/flac/*/*.flac")))
    assert len(words) == 350
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        by_word = pool.map(one_word, words, chunksize=5)
    frames = np.vstack(by_word)
    ## The folder of a word is its language
    language = np.repeat([os.path.basename(os.path.dirname(word)) for word in words],
                         [len(x) for x in by_word])

    def has_value(x):
        return np.isfinite(x) & (x > -199.999)

    with open(os.path.join(here, "../results/hnr_cc_limit.csv"), "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["limit_hz", "voicing", "frames", "one_only", "median_db", "p95_db",
                      "over_1_db", "mean_db"])
        for i, limit in enumerate(limits):
            for voicing, keep in (("all", slice(None)), ("voiced", frames[:, 1] == 1),
                                  ("unvoiced", frames[:, 1] == 0)):
                praat_hnr, ours = frames[keep, 0], frames[keep, 2 + i]
                both = has_value(praat_hnr) & has_value(ours)
                d = (ours - praat_hnr)[both]
                out.writerow([limit, voicing, len(ours),
                              round(float(np.mean(has_value(praat_hnr) != has_value(ours))), 6),
                              *(round(float(v), 6) for v in (np.median(abs(d)), np.quantile(abs(d), .95),
                                                            np.mean(abs(d) > 1), d.mean()))])

    with open(os.path.join(here, "../results/hnr_cc_limit_by_language.csv"), "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["limit_hz", "lang", "frames", "unvoiced", "p95_db"])
        for i, limit in enumerate(limits):
            for lang in np.unique(language):
                praat_hnr, voiced, ours = frames[language == lang][:, [0, 1, 2 + i]].T
                both = has_value(praat_hnr) & has_value(ours)
                out.writerow([limit, lang, int(both.sum()), round(float(np.mean(voiced[both] == 0)), 6),
                              round(float(np.quantile(abs(ours - praat_hnr)[both], .95)), 6)])
