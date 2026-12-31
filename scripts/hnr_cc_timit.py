"""In which sounds do Praatfan and Praat differ in HNR (cc)?

Compares the two programs, both with their default settings, on 200 sentences of the
TIMIT test set, and assigns each frame to the phone at its center. Praat's side is its
output only, through parselmouth. Praatfan's pure-Python backend is used, which gives
the same figures as the Rust engine.

TIMIT is licensed (LDC93S1) and is not included; only counts are written, to
results/hnr_cc_timit.csv: per type of sound and voicing (nearest Praat pitch (ac)
frame voiced), the frames, those with a value in both programs, how many of these
differ by more than 1 dB, and in how many of those Praatfan's value is the lower one. The
last two columns repeat "both" and "over_1_db" with Praat's limit, half the sample rate,
in place of Praatfan's 600 Hz (see hnr_cc_limit.py).

    ../venv/bin/python hnr_cc_timit.py TIMIT_FOLDER      (from scripts/; holds TRAIN and TEST)
"""
import csv
import glob
import os
import random
import sys
from collections import Counter
from multiprocessing import Pool

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import parselmouth
from parselmouth.praat import call
from praatfan import harmonicity
from praatfan.sound import Sound

from hnr_cc_limit import with_limit

here = os.path.dirname(os.path.abspath(__file__))
n_sentences = 200
sound_types = {
    "sibilant": "s sh z zh",
    "affricate": "ch jh",
    "other fricative": "f th v dh hh hv",
    "stop release": "p t k b d g",
    "stop closure": "pcl tcl kcl bcl dcl gcl q dx",
    "vowel": "iy ih eh ey ae aa aw ay ah ao oy ow uh uw ux er ax ix axr ax-h",
    "sonorant consonant": "m n ng em en eng nx l r w y el",
    "silence": "h# pau epi",
}
type_of = {phone: name for name, phones in sound_types.items() for phone in phones.split()}


def one_sentence(labels):
    praat_sound = parselmouth.Sound(labels[:-len(".PHN")] + ".WAV")
    praat = call(praat_sound, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
    praat_hnr, times = np.array(praat.values[0]), np.array(praat.xs())
    pitch = call(praat_sound, "To Pitch (ac)", 0, 75, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 600)
    nearest = np.abs(times[:, None] - np.array(pitch.xs())[None, :]).argmin(axis=1)
    voiced = pitch.selected_array["frequency"][nearest] > 0
    sound = Sound(praat_sound.values[0], praat_sound.sampling_frequency)
    ours = np.array(harmonicity.sound_to_harmonicity_cc(sound).values, float)
    ours_praat_limit = with_limit(sound, 0)
    assert len(ours) == len(ours_praat_limit) == len(praat_hnr)
    both = (praat_hnr > -199.999) & (ours > -199.999)
    apart = both & (abs(ours - praat_hnr) > 1)
    both_praat_limit = (praat_hnr > -199.999) & (ours_praat_limit > -199.999)
    apart_praat_limit = both_praat_limit & (abs(ours_praat_limit - praat_hnr) > 1)

    ## The phone at the center of each frame; the times in the label files are in samples
    with open(labels) as f:
        phones = [line.split() for line in f]
    ends = np.array([int(end) for _, end, _ in phones]) / praat_sound.sampling_frequency
    counts = Counter()
    for i, position in enumerate(np.searchsorted(ends, times, side="right")):
        ## After the last label
        kind = type_of[phones[position][2]] if position < len(phones) else "silence"
        key = (kind, bool(voiced[i]))
        counts[key + ("frames",)] += 1
        counts[key + ("both",)] += int(both[i])
        counts[key + ("over_1_db",)] += int(apart[i])
        counts[key + ("lower",)] += int(apart[i] and ours[i] < praat_hnr[i])
        counts[key + ("both_praat_limit",)] += int(both_praat_limit[i])
        counts[key + ("over_1_db_praat_limit",)] += int(apart_praat_limit[i])
    return counts


if __name__ == "__main__":
    if len(sys.argv) != 2 or not os.path.isdir(os.path.join(sys.argv[1], "TEST")):
        sys.exit("usage: hnr_cc_timit.py TIMIT_FOLDER (the folder that holds TRAIN and TEST)")
    ## SA1 and SA2 are the two sentences that every speaker reads
    sentences = sorted(path for path in glob.glob(os.path.join(sys.argv[1], "TEST/*/*/*.PHN"))
                       if not os.path.basename(path).startswith("SA"))
    random.seed(1)
    sentences = random.sample(sentences, n_sentences)
    with Pool(max(1, os.cpu_count() // 2)) as pool:
        total = sum(pool.imap_unordered(one_sentence, sentences, chunksize=5), Counter())
    with open(os.path.join(here, "../results/hnr_cc_timit.csv"), "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        columns = ["frames", "both", "over_1_db", "lower", "both_praat_limit", "over_1_db_praat_limit"]
        out.writerow(["sound", "voicing"] + columns)
        for kind in sound_types:
            for voiced in (False, True):
                out.writerow([kind, "voiced" if voiced else "unvoiced"] + [total[kind, voiced, c] for c in columns])
