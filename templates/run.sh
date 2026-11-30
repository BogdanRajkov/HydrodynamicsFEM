#!/bin/bash
# Usage: ./run.sh bifluid   <dT> <dV> <Ue0> <Up0>
#        ./run.sh diffusive <dT> <dV>
#        ./run.sh mixed     <dT> <dV> <U0>
# Generated from templates/run.sh by setup_run.sh: edit the template, not this copy.

export MATHEMATICA_USERBASE="~/.Mathematica"
root="@ROOT@"
run_path="@RUN_PATH@"  # run dir relative to the repo root, e.g. graphite/strongElDoped

usage() { sed -n '2,4s/^# *//p' "$0"; exit 1; }

kind=$1; dT=$2; dV=$3
[ -n "$kind" ] && [ -n "$dT" ] && [ -n "$dV" ] || usage
case "$kind" in
    bifluid)
        [ $# -eq 5 ] || usage
        Ue0=$4; Up0=$5
        dir="bifluid-dT-${dT}K-dV-${dV}mV-Ue0-${Ue0}-Up0-${Up0}"
        link="dT-${dT}K-dV-${dV}mV-Ue0-${Ue0}-Up0-${Up0}";;
    diffusive)
        [ $# -eq 3 ] || usage
        dir="diffusive-dT-${dT}K-dV-${dV}mV"
        link="diff-dT-${dT}K-dV-${dV}mV";;
    mixed)
        [ $# -eq 4 ] || usage
        U0=$4
        dir="mixed-dT-${dT}K-dV-${dV}mV-U0-${U0}"
        link="$dir";;
    *) usage;;
esac

if [ ! -f "$kind.wls" ]; then echo "no $kind.wls here: run $root/setup_run.sh --$kind first"; exit 1; fi
if [ -d "$dir" ]; then echo "skipping $dir (already exists)"; exit 0; fi

mkdir "$dir"
cd "$dir"

cp "../$kind.wls" .
sed -i -e "s/!dT/$dT/g" -e "s/!dV/$dV/g" \
       -e "s/!Ue0/$Ue0/g" -e "s/!Up0/$Up0/g" -e "s/!U0/$U0/g" \
       -e "s/!caseDir/$dir/g" "$kind.wls"
if grep -qE '!(dT|dV|Ue0|Up0|U0|caseDir)' "$kind.wls"; then
    echo "unfilled placeholder left in $dir/$kind.wls"; exit 1
fi

echo "running $kind: dT $dT dV $dV ${Ue0:+Ue0 $Ue0 Up0 $Up0}${U0:+U0 $U0}"
nice -14 math -script "$kind.wls" >& out.log || echo "math exited with status $?"

cd ..

path="$HOME/FEMdata/${run_path}/${dir}/"
suffix="-sparse-linear.npy"
source "$root/.venv/bin/activate"
for f in solutions Q J; do
    python "$root/csv2npy.py" "${path}${f}.csv" > "$dir/csv2npy-$f.log" 2>&1 &
done
wait
deactivate

# results/ links: main solution, then heat (Q-) and charge (J-) fluxes; link carries the kind prefix
prefixes=("" "Q-" "J-")
mkdir -p results
i=0
for f in solutions Q J; do
    ln -sfn "${path}${f}${suffix}" "results/${prefixes[$i]}${link}.npy"
    i=$((i + 1))
done
