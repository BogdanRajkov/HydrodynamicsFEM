#!/bin/bash
# Set up (or refresh) a run directory from templates/.
#
# Usage: cd <RUN> && <path to>/setup_run.sh [--bifluid] [--diffusive] [--mixed] [-f]
#
#   --bifluid    copy bifluid.wls   (bifluid VTE)
#   --diffusive  copy diffusive.wls (diffusive TE, no velocities)
#   --mixed      copy mixed.wls     (single-fluid / mixed case)
#   -f           also overwrite an existing parallel.sh (otherwise only its CASES line is updated)
#
# At least one case flag is required. <RUN> is any directory under the repo root, at the top
# level or inside a group dir (e.g. graphite/strongElDoped), that has its coefficients in
# <RUN>/parameters/. The .wls files and run.sh are always regenerated; edit templates/
# rather than the copies.

set -e

usage() { sed -n '2,15s/^# \{0,1\}//p' "$0"; exit "$1"; }

root=$(cd "$(dirname "$0")" && pwd)
tpl="$root/templates"

cases=()
force=0
for a in "$@"; do
    case $a in
        --bifluid|--diffusive|--mixed) cases+=("${a#--}");;
        -f|--force) force=1;;
        -h|--help) usage 0;;
        *) echo "unknown option: $a"; usage 1;;
    esac
done
[ ${#cases[@]} -gt 0 ] || usage 1

case "$PWD/" in
    "$root/"*/) ;;
    *) echo "run this from a run directory inside $root"; exit 1;;
esac
if [ "$PWD" = "$root" ] || [ "$PWD" = "$tpl" ] || [ ! -d parameters ]; then
    echo "$PWD is not a run directory (a run directory contains parameters/)"; exit 1
fi
run=$(basename "$PWD")
run_path=${PWD#"$root"/}   # e.g. graphite/strongElDoped, or just graphiteDiffusive

if [ ! -f parameters/effective_coefficients.csv ]; then
    echo "warning: $run_path/parameters/effective_coefficients.csv not found"
fi

sub() {
    sed -e "s|@RUN_NAME@|$run|g" -e "s|@RUN_PATH@|$run_path|g" -e "s|@ROOT@|$root|g" \
        -e "s|@CASES@|${cases[*]}|g" "$tpl/$1" > "$2"
}

for c in "${cases[@]}"; do
    sub "$c.wls" "$c.wls"
    echo "wrote $run_path/$c.wls"
done

sub run.sh run.sh
chmod +x run.sh
echo "wrote $run_path/run.sh"

if [ ! -f parallel.sh ] || [ $force -eq 1 ]; then
    sub parallel.sh parallel.sh
    echo "wrote $run_path/parallel.sh (CASES=\"${cases[*]}\")"
else
    sed -i "s|^CASES=.*|CASES=\"${cases[*]}\"|" parallel.sh
    echo "kept $run_path/parallel.sh, set CASES=\"${cases[*]}\""
fi
chmod +x parallel.sh

mkdir -p results
