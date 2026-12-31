#!/bin/sh
# Same computer, same Python, different glibc: machine_identity.py inside
# containers of older and newer Linux systems. A container brings its own
# glibc and uses the host's processor and kernel.
#
#   cd DIR && sh machine_containers.sh
#
# DIR holds machine_identity.py, flac/ (the words) and venv/ (made by uv, whose
# Python runs in any of these images). Needs docker.
set -eu
python=$(readlink -f venv/bin/python)
uv_dir=$HOME/.local/share/uv
in_image() {
    image=$1; shift
    docker run --rm --network none -u "$(id -u):$(id -g)" \
        -v "$uv_dir:$uv_dir:ro" -v "$PWD:$PWD" -w "$PWD" "$image" "$@"
}

# The C math functions alone. glibc: 2.24, 2.28, 2.31, 2.36, 2.41, and the newest
for image in debian:9 debian:10 debian:11 debian:12 debian:13 fedora:latest; do
    in_image "$image" "$python" machine_identity.py flac \
        "libm_$(echo "$image" | tr -d ':').txt" --libm-only
done
"$python" machine_identity.py flac libm_host.txt --libm-only
sha256sum libm_*.txt      # equal sums: every value is the same

# All the analyses, under an older and a newer glibc
for image in debian:10 debian:13; do
    in_image "$image" venv/bin/python machine_identity.py flac \
        "run_$(echo "$image" | tr -d ':').npz"
done
