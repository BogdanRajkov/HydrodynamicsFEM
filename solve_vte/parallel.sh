#!/bin/bash
# Launches run.sh in the background for every (dT, dV) below and every case in CASES.
# Generated from templates/parallel.sh by setup_run.sh. Edit the loops here freely:
# re-running setup_run.sh only rewrites the CASES line (unless given -f).

CASES="@CASES@"

Ue0=0; Up0=0  # bifluid velocity boundary conditions
U0=0          # mixed velocity boundary condition

for dT in 0.1
do
for dV in -1 # 6 3 -3 -6
do
    for kind in $CASES
    do
        case $kind in
            bifluid)   args=("$Ue0" "$Up0");;
            diffusive) args=();;
            mixed)     args=("$U0");;
        esac
        echo "launching $kind dT $dT dV $dV ${args[*]}"
        ./run.sh "$kind" "$dT" "$dV" "${args[@]}" > "out-$kind-$dT-$dV.log" 2>&1 &
    done
done
done
