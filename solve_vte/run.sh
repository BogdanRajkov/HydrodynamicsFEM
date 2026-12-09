#!/bin/bash
# Run one case of a run directory: solve, convert the output to .npy, link it into results/.
#
# Usage: run.sh <run_dir> bifluid   <dT> <dV> <Ue0> <Up0>
#        run.sh <run_dir> diffusive <dT> <dV>
#        run.sh <run_dir> mixed     <dT> <dV> <U0>
#
# <run_dir> must have been prepared with setup_run.sh (it needs run.conf, which also sets
# GEOMETRY, default tunnel, and SLIP_FACTOR, default 0.001). Can be run from anywhere. Raw solver output goes to
# $DATA_DIR/<case>/ (DATA_DIR comes from <run_dir>/run.conf);
# logs and run_info.txt go to <run_dir>/<case>/. Environment overrides: PYTHON (interpreter used
# for csv2npy.py, default <repo>/.venv/bin/python).

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(dirname "$here")
export MATHEMATICA_USERBASE="~/.Mathematica"

usage() { sed -n '2,7s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"; exit 1; }

[ $# -ge 4 ] || usage
run_dir=$(cd "$1" 2>/dev/null && pwd) || { echo "no such run directory: $1"; exit 1; }
kind=$2; dT=$3; dV=$4
case "$kind" in
    bifluid)
        [ $# -eq 6 ] || usage
        Ue0=$5; Up0=$6
        args=("$dT" "$dV" "$Ue0" "$Up0")
        dir="bifluid-dT-${dT}K-dV-${dV}mV-Ue0-${Ue0}-Up0-${Up0}"
        link="dT-${dT}K-dV-${dV}mV-Ue0-${Ue0}-Up0-${Up0}";;
    diffusive)
        [ $# -eq 4 ] || usage
        args=("$dT" "$dV")
        dir="diffusive-dT-${dT}K-dV-${dV}mV"
        link="diff-dT-${dT}K-dV-${dV}mV";;
    mixed)
        [ $# -eq 5 ] || usage
        U0=$5
        args=("$dT" "$dV" "$U0")
        dir="mixed-dT-${dT}K-dV-${dV}mV-U0-${U0}"
        link="$dir";;
    *) usage;;
esac

if [ ! -f "$run_dir/run.conf" ]; then
    echo "$run_dir has no run.conf: run $here/setup_run.sh $1 first"; exit 1
fi
. "$run_dir/run.conf"
GEOMETRY=${GEOMETRY:-tunnel}
SLIP_FACTOR=${SLIP_FACTOR:-0.001}
[ -n "$DATA_DIR" ] || { echo "DATA_DIR is not set in $run_dir/run.conf"; exit 1; }

case_dir="$run_dir/$dir"
data="$DATA_DIR/$dir"
if [ -d "$case_dir" ]; then echo "skipping $dir (already exists)"; exit 0; fi
mkdir "$case_dir" || exit 1

# what produced this case; the solver scripts are shared, so the commit identifies them
{
    echo "case:    $dir"
    echo "args:    $kind ${args[*]}"
    echo "date:    $(date -Is)"
    echo "host:    $(hostname)"
    echo "commit:  $(git -C "$here" rev-parse HEAD 2>/dev/null || echo unknown)"
    if [ -n "$(git -C "$here" status --porcelain --untracked-files=no -- . 2>/dev/null)" ]; then
        echo "dirty:   yes (tracked files in $(basename "$here")/ differ from the commit)"
    fi
    echo "geometry: $GEOMETRY"
    echo "slip:     $SLIP_FACTOR"
    echo "data:    $data"
} > "$case_dir/run_info.txt"

echo "running $kind: ${args[*]}"
nice -14 math -script "$here/$kind.wls" "$run_dir" "$data" "${args[@]}" "$GEOMETRY" "$SLIP_FACTOR" >& "$case_dir/out.log" \
    || echo "math exited with status $?"

suffix="-sparse-linear.npy"
py=${PYTHON:-$repo/.venv/bin/python}
[ -x "$py" ] || py=python3
for f in solutions Q J; do
    "$py" "$here/csv2npy.py" "$data/$f.csv" --geometry "$GEOMETRY" > "$case_dir/csv2npy-$f.log" 2>&1 &
done
wait

# results/ links: main solution, then heat (Q-) and charge (J-) fluxes; link carries the kind prefix
prefixes=("" "Q-" "J-")
mkdir -p "$run_dir/results"
i=0
for f in solutions Q J; do
    ln -sfn "$data/${f}${suffix}" "$run_dir/results/${prefixes[$i]}${link}.npy"
    i=$((i + 1))
done
