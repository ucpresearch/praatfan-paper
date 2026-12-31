# Praatfan: the paper

The source, recordings and scripts of the paper on
[Praatfan](https://github.com/ucpresearch/praatfan-core-clean), a clean-room,
MIT-licensed reimplementation of several of Praat's acoustic analyses.

- `paper/praatfan.qmd`: the paper, with the code behind its numbers (Quarto, R and Python).
- `paper/web/vowel.html`: a complete web page that measures the vowel of the section "JavaScript and web pages". After
  `setup.sh`, run `python3 -m http.server` in `paper/web/` and open
  <http://localhost:8000/vowel.html>. Choose `hypothesis.wav` in the same folder, which
  `setup.sh` makes.
- `paper/web/value-at.mjs`: a JavaScript function that looks up a value at a given time, for
  Node.js and browsers; the page and that section use it.
- `data/lingualibre-cc0/`: 350 recorded words in seven languages, with their own README.
- `scripts/`: experiments that are run by hand, and a tool to compare the programs on your
  own recording.
- `results/`: small tables that the paper reads: those from the scripts, and the
  comparison with formants measured by hand.

## Compare the programs on your own recording

```sh
pip install praat-parselmouth==0.4.7 praatfan==0.2.0 praatfan-rust==0.2.0 praatfan-gpl==0.2.0
python scripts/check_praatfan.py my_recording.wav
```

The recording has to be mono. This needs nothing else from this repository.

## Render the paper

You need [Quarto](https://quarto.org), R, Python 3, [Node.js](https://nodejs.org) (we used
version 20), and TeX Live with LuaLaTeX and the fonts Gentium 7 (package `gentium-sil`), New Computer Modern and FreeSerif.

```sh
sh setup.sh
cd paper
quarto render praatfan.qmd
```

`setup.sh` installs everything else inside this directory. The first render runs every
analysis and takes about 40 minutes; later ones take a minute or two, because they read the
saved values from `scratch/`. If you change any of the sounds, delete `scratch/cache` first.
The analyses use all the processor cores but two; to use fewer, set `PFP_JOBS`, for example
`PFP_JOBS=4 quarto render praatfan.qmd`.

We used Quarto 1.10.18, R 4.6.2, and Python 3.12. `setup.sh` installs the versions of the
Python packages that we used, and the current versions of the R packages.

The paper accepts only the compiled engines it was written with, the version 0.2.0 programs
for Linux on 64-bit Intel/AMD processors. Render it on such a computer.

## Formants measured by hand

The recordings of Hillenbrand et al. (1995) are not included, and the paper then reads
`results/h95_error.csv` and `results/h95_pair.csv`. To run that comparison yourself,
download `h95-alldata.zip` from
<https://github.com/santiagobarreda/hillenbrand_et_al_1995> and unpack it, so that its files
(`vowdata.dat`, `timedata.dat` and others) are in `external-data/h95/`. Then unpack `men.zip`,
`women.zip` and `kids.zip`, which are among them, into `men/`, `women/` and `kids/` there.

## Experiments run by hand

- `scripts/hnr_cc_limit.py`: harmonicity by cross-correlation with other pitch limits than
  600 Hz. Run it with `../venv/bin/python hnr_cc_limit.py` from `scripts/`.
- `scripts/hnr_cc_timit.py`: in which sounds Praatfan and Praat differ in harmonicity by
  cross-correlation, in 200 sentences of TIMIT (LDC93S1, not included). Run it with
  `../venv/bin/python hnr_cc_timit.py TIMIT_FOLDER` from `scripts/`.
- `scripts/h95_pitch.py`: how high Praat's pitch gets in the recordings of Hillenbrand et al.
  (1995), when it may search above 600 Hz. It needs the recordings in `external-data/h95/`
  (see above). Run it with `../venv/bin/python h95_pitch.py` from `scripts/`.
- `scripts/machine_identity.py` saves every value of every program on one computer, and
  `scripts/machine_compare.py` compares such runs bit for bit.
  `scripts/machine_containers.sh` repeats them under other versions of glibc, and
  `scripts/machine_wasm.py` checks the WebAssembly version.

The runs in `results/machines_*.csv`, where `base` is the run compared with:

| run | processor | what differs |
|---|---|---|
| `intel` | Intel, glibc 2.43 | |
| `intel_nofma` | the same | `GLIBC_TUNABLES=glibc.cpu.hwcaps=-AVX2,-FMA,-AVX,-FMA4` |
| `intel_source` | the same | parselmouth compiled on that computer |
| `arm` | ARM, glibc 2.39 | parselmouth compiled on that computer |
| `arm_nofuse` | the same | parselmouth compiled with `-ffp-contract=off` |
| `arm_debian10`, `arm_debian13` | the same | in containers with glibc 2.28 and 2.41 |

These runs used numpy 2.5.5, scipy 1.18.1, soundfile 0.14.0, praat-parselmouth 0.4.7, and
version 0.2.0 of praatfan, praatfan-rust and praatfan-gpl.

## Cite

```bibtex
@misc{cohenpriva2026praatfan,
  author = {Cohen Priva, Uriel},
  title  = {Praatfan: a permissively licensed acoustic analysis library for {Python}, {R}, and web applications},
  year   = {2026},
  publisher = {Zenodo},
  doi    = {10.5281/zenodo.25835810},
  url    = {https://doi.org/10.5281/zenodo.25835810}
}
```

## Licenses

The text of the paper is under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and the code, including the code
inside the paper, is under the MIT license (`LICENSE`). The recordings are in the public domain (CC0);
`data/lingualibre-cc0/words.tsv` names the speakers and the source of each file.
