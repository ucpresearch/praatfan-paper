"""How high is the pitch of speech? Praat's pitch in all recordings of Hillenbrand et al. (1995).

Each recording (a /hVd/ word) gives one value: the median pitch of its voiced frames,
from Praat's To Pitch (ac) through parselmouth. All settings are Praat's defaults, except
the ceiling: with the default of 600 Hz no value could be higher, so 1000 and 2000 Hz are
used as well. As a check, the medians are compared with the pitch that comes with the data.

A median hides short peaks, so single voiced frames are counted too: in the whole word, and in
the vowel, whose start and end come with the data (timedata.dat). Frames above 600 Hz are
almost all in the noise before the vowel, which Praat sometimes calls voiced.

The recordings are not included (see the paper for where to get them); only a summary is
written, to results/h95_pitch.csv: one row per ceiling and speaker group.

    ../venv/bin/python h95_pitch.py [H95_FOLDER]      (from scripts/; a few seconds)
"""
import csv
import glob
import os
import re
import sys
from multiprocessing import Pool

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import parselmouth
from parselmouth.praat import call

here = os.path.dirname(os.path.abspath(__file__))
folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "../external-data/h95")
ceilings = [600, 1000, 2000]
groups = {"m": "men", "w": "women", "b": "boys", "g": "girls"}


def read_vowel_times():
    """Start and end of the vowel in each recording, in seconds (in the file: milliseconds)."""
    times = {}
    with open(os.path.join(folder, "timedata.dat"), errors="replace") as f:
        for line in f:
            if re.match(r"\s*[mwbg]\d\d[a-z]{2}\s", line):
                name, start, end = line.split()[:3]
                times[name] = float(start) / 1000, float(end) / 1000
    return times


def one_recording(job):
    wav, (start, end) = job
    sound = parselmouth.Sound(wav)
    medians, frames = [], []
    for ceiling in ceilings:
        pitch = call(sound, "To Pitch (ac)", 0, 75, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, ceiling)
        hz = pitch.selected_array["frequency"]
        times = np.array(pitch.xs())
        medians.append(np.median(hz[hz > 0]) if (hz > 0).any() else np.nan)
        ## The voiced frames of the word, and those in its vowel
        frames.append((hz[hz > 0], hz[(hz > 0) & (times >= start) & (times <= end)]))
    return os.path.basename(wav)[:-4], medians, frames


if __name__ == "__main__":
    wavs = sorted(w for d in ("men", "women", "kids") for w in glob.glob(os.path.join(folder, d, "*.wav")))
    vowel_times = read_vowel_times()
    jobs = [(wav, vowel_times[os.path.basename(wav)[:-4]]) for wav in wavs]
    with Pool(4) as pool:
        measured = pool.map(one_recording, jobs, chunksize=20)
    names = [name for name, _, _ in measured]
    medians = np.array([values for _, values, _ in measured])
    group_of = np.array([groups[name[0]] for name in names])

    ## The pitch that comes with the data: third column of vowdata.dat; 0 is "not measured"
    published = {}
    with open(os.path.join(folder, "vowdata.dat"), errors="replace") as f:
        for line in f:
            if re.match(r"\s*[mwbg]\d\d[a-z]{2}\s", line):
                published[line.split()[0]] = float(line.split()[2])
    reference = np.array([published.get(name) or np.nan for name in names])

    rows = []
    for column, ceiling in enumerate(ceilings):
        hz = medians[:, column]
        for group in ["all", "children", *groups.values()]:
            members = {"all": list(groups.values()), "children": ["boys", "girls"]}.get(group, [group])
            in_group = np.isin(group_of, members)
            x = hz[in_group & ~np.isnan(hz)]
            off = np.abs(hz / reference - 1)[in_group & ~np.isnan(hz) & ~np.isnan(reference)]
            in_word, in_vowel = (
                np.concatenate([frames[column][part] for (_, _, frames), use in zip(measured, in_group) if use])
                for part in (0, 1))
            rows.append(dict(
                ceiling_hz=ceiling, group=group, recordings=int(in_group.sum()), with_pitch=len(x),
                median=round(np.median(x), 1), p95=round(np.percentile(x, 95), 1),
                p99=round(np.percentile(x, 99), 1), max=round(x.max(), 1),
                over_350=int((x > 350).sum()), over_600=int((x > 600).sum()),
                over_10_percent_from_published=int((off > .1).sum()), compared=len(off),
                frames=len(in_word), frames_over_600=int((in_word > 600).sum()),
                vowel_frames=len(in_vowel), vowel_frames_over_600=int((in_vowel > 600).sum()),
                vowel_frames_p99_9=round(np.percentile(in_vowel, 99.9), 1),
                vowel_frames_max=round(in_vowel.max(), 1)))
        for i in np.argsort(-np.nan_to_num(hz))[:8]:
            print(ceiling, names[i], round(hz[i], 1), "published", reference[i])
    with open(os.path.join(here, "../results/h95_pitch.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
