#!/bin/sh
# Everything the paper needs, inside this directory: a Python environment (venv), an R
# library (rlib), the compiled engines (engines), the web build (paper/web/praatfan-wasm)
# and a cache (scratch).
#
#   sh setup.sh
#
# Needs python3 with venv, R and curl; rendering also needs Node.js. The engines are downloaded from the
# v0.2.0 releases of Praatfan and Praatfan GPL.
set -eu
cd "$(dirname "$0")"
mkdir -p rlib engines scratch
PRAATFAN_LIB=$PWD/rlib
export PRAATFAN_LIB

[ -x venv/bin/python ] || python3 -m venv venv
venv/bin/python -m pip install --quiet praatfan==0.2.0 praatfan-rust==0.2.0 \
    praat-parselmouth==0.4.7 numpy==2.5.5 scipy==1.18.1 pandas==3.1.2 \
    pyarrow==26.0.1 soundfile==0.14.0 praatio==6.2.2

# R packages that are missing go into rlib too
R_LIBS=$PRAATFAN_LIB Rscript -e '
  wanted <- c("arrow", "data.table", "glue", "jsonlite", "knitr", "openssl",
              "readtextgrid", "reticulate", "rmarkdown", "V8")
  missing <- setdiff(wanted, rownames(installed.packages()))
  if (length(missing))
      install.packages(missing, lib = Sys.getenv("PRAATFAN_LIB"),
                       repos = "https://cloud.r-project.org")'

# The R package praatfan, from the v0.2.0 tag
download=$(mktemp -d)
curl -fsSL -o "$download/praatfan.tar.gz" \
    https://github.com/ucpresearch/praatfan-core-clean/archive/refs/tags/v0.2.0.tar.gz
tar xzf "$download/praatfan.tar.gz" -C "$download"
R_LIBS=$PRAATFAN_LIB R CMD INSTALL -l rlib "$download/praatfan-core-clean-0.2.0/r-package"

# The web build, for the JavaScript example
curl -fsSL -o "$download/wasm.tar.gz" \
    https://github.com/ucpresearch/praatfan-core-clean/releases/download/v0.2.0/praatfan-wasm.tar.gz
echo "d6c46b90b42d42e4293a599c31d18250e2231942de13d8ccd3458711b77fff55  $download/wasm.tar.gz" |
    sha256sum -c -
mkdir -p paper/web/praatfan-wasm
tar xzf "$download/wasm.tar.gz" -C paper/web/praatfan-wasm
rm -r "$download"

# A WAV copy of "hypothesis", for the web page (the paper makes the same one)
venv/bin/python -c "
import soundfile
samples, rate = soundfile.read('data/lingualibre-cc0/flac/eng/eng_172791337.flac', dtype='int16')
soundfile.write('paper/web/hypothesis.wav', samples, rate, subtype='PCM_16')"

# The compiled engines
XDG_DATA_HOME=$PWD/engines R_LIBS=$PRAATFAN_LIB Rscript -e '
  library(praatfan)
  pf_setup(engine = "open", ref = "v0.2.0", where = "user")
  pf_setup(engine = "gpl",  ref = "v0.2.0", where = "user")'

venv/bin/python -c "
import importlib.metadata as m, parselmouth
print('praatfan', m.version('praatfan'), '/ Praat', parselmouth.PRAAT_VERSION)"
