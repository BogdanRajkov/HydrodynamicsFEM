#!/bin/bash
# Prepare a run directory for run.sh / parallel.sh. Safe to repeat: it never touches existing
# cases, results or data, and keeps existing files unless -f is given.
#
# Usage: setup_run.sh <run_dir> [--data-dir DIR] [--geometry NAME] [--slip-factor X] [-f]
#
#   --data-dir DIR  where the raw solver output (large .csv/.npy files) is stored.
#                   Default: ${FEMDATA:-$HOME/FEMdata}/<name>, where <name> is the run
#                   directory's path relative to <repo>/runs/ (or just its basename if
#                   it is somewhere else).
#   --geometry NAME geometry of the simulation: geometry_NAME.wl must exist in this directory
#                   (tunnel, bottle, star, ...). Default: tunnel. Changing the geometry of an
#                   existing run.conf requires -f.
#   --slip-factor X factor on the slip viscosity within viscBound of the walls. Default:
#                   0.001; 1 means no slip layer. Changing it in an existing run.conf requires -f.
#   -f              overwrite an existing run.conf / cases.txt
#
# Creates, inside <run_dir>:
#   parameters/  (if missing; put effective_coefficients.csv there)
#   results/     (links to the converted solutions, filled in by run.sh)
#   run.conf     (RUN_NAME, DATA_DIR, GEOMETRY and SLIP_FACTOR, read by run.sh)
#   cases.txt    (example case list for parallel.sh)
# The solver scripts themselves are not copied: run.sh and parallel.sh use the ones in
# this directory.

set -e

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(dirname "$here")

usage() { sed -n '2,24s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"; exit "$1"; }

run_dir=""; data_dir=""; geometry=""; slip=""; force=0
while [ $# -gt 0 ]; do
    case $1 in
        --data-dir) [ $# -ge 2 ] || usage 1; data_dir=$2; shift;;
        --geometry) [ $# -ge 2 ] || usage 1; geometry=$2; shift;;
        --slip-factor) [ $# -ge 2 ] || usage 1; slip=$2; shift;;
        -f|--force) force=1;;
        -h|--help) usage 0;;
        -*) echo "unknown option: $1"; usage 1;;
        *) [ -z "$run_dir" ] || usage 1; run_dir=$1;;
    esac
    shift
done
[ -n "$run_dir" ] || usage 1
if [ -n "$geometry" ] && [ ! -f "$here/geometry_$geometry.wl" ]; then
    echo "unknown geometry '$geometry': $here/geometry_$geometry.wl not found"; exit 1
fi

if [ -n "$slip" ] && ! [[ $slip =~ ^[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?$ ]]; then
    echo "--slip-factor must be a non-negative number, not '$slip'"; exit 1
fi

mkdir -p "$run_dir/parameters" "$run_dir/results"
run_dir=$(cd "$run_dir" && pwd)

case "$run_dir/" in
    "$repo/runs/"*/) name=${run_dir#"$repo/runs/"};;
    *) name=$(basename "$run_dir");;
esac
[ -n "$data_dir" ] || data_dir="${FEMDATA:-$HOME/FEMdata}/$name"

if [ ! -f "$run_dir/parameters/effective_coefficients.csv" ]; then
    echo "warning: $run_dir/parameters/effective_coefficients.csv not found"
fi

if [ -f "$run_dir/run.conf" ] && [ $force -eq 0 ] && [ -n "$geometry" ]; then
    old_geometry=$(. "$run_dir/run.conf"; echo "${GEOMETRY:-tunnel}")
    if [ "$geometry" != "$old_geometry" ]; then
        echo "error: $run_dir/run.conf has GEOMETRY=$old_geometry, not $geometry; rerun with -f to overwrite it"
        exit 1
    fi
fi
if [ -f "$run_dir/run.conf" ] && [ $force -eq 0 ] && [ -n "$slip" ]; then
    old_slip=$(. "$run_dir/run.conf"; echo "${SLIP_FACTOR:-0.001}")
    if [ "$slip" != "$old_slip" ]; then
        echo "error: $run_dir/run.conf has SLIP_FACTOR=$old_slip, not $slip; rerun with -f to overwrite it"
        exit 1
    fi
fi
geometry=${geometry:-tunnel}
slip=${slip:-0.001}

if [ ! -f "$run_dir/run.conf" ] || [ $force -eq 1 ]; then
    {
        echo "# written by setup_run.sh; read by run.sh"
        printf 'RUN_NAME=%q\n' "$name"
        printf 'DATA_DIR=%q\n' "$data_dir"
        printf 'GEOMETRY=%q\n' "$geometry"
        printf 'SLIP_FACTOR=%q\n' "$slip"
    } > "$run_dir/run.conf"
    echo "wrote $run_dir/run.conf (DATA_DIR=$data_dir, GEOMETRY=$geometry, SLIP_FACTOR=$slip)"
else
    echo "kept existing $run_dir/run.conf ($(grep '^DATA_DIR=' "$run_dir/run.conf"))"
fi

if [ ! -f "$run_dir/cases.txt" ] || [ $force -eq 1 ]; then
    cat > "$run_dir/cases.txt" <<'EOF'
# One case per line for parallel.sh: kind followed by the arguments run.sh expects.
#bifluid   0.1 -1 0 0     # dT dV Ue0 Up0
#diffusive 0.1 -1         # dT dV
#mixed     0.1 -1 0       # dT dV U0
EOF
    echo "wrote $run_dir/cases.txt (all cases commented out)"
fi
