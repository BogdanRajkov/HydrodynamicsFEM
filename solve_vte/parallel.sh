#!/bin/bash
# Launch run.sh in the background for every case listed in a run directory, then wait for all.
#
# Usage: parallel.sh <run_dir> [cases_file]
#
# cases_file defaults to <run_dir>/cases.txt. One case per line, in the form run.sh expects
# after the run directory (blank lines and # comments are ignored):
#     bifluid   0.1 -1 0 0     # kind dT dV Ue0 Up0
#     diffusive 0.1 -1         # kind dT dV
#     mixed     0.1 -1 0       # kind dT dV U0
# Cases whose directory already exists are skipped by run.sh, so the list can be extended and
# the script re-run.

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

usage() { sed -n '2,13s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"; exit 1; }

[ $# -ge 1 ] && [ $# -le 2 ] || usage
run_dir=$(cd "$1" 2>/dev/null && pwd) || { echo "no such run directory: $1"; exit 1; }
cases=${2:-$run_dir/cases.txt}
[ -f "$cases" ] || { echo "no cases file: $cases"; exit 1; }

while read -r -a case_args; do
    [ ${#case_args[@]} -gt 0 ] || continue
    [[ ${case_args[0]} == \#* ]] && continue
    # drop trailing comment
    for i in "${!case_args[@]}"; do
        if [[ ${case_args[$i]} == \#* ]]; then case_args=("${case_args[@]:0:$i}"); break; fi
    done
    echo "launching ${case_args[*]}"
    "$here/run.sh" "$run_dir" "${case_args[@]}" > "$run_dir/out-$(IFS=-; echo "${case_args[*]}").log" 2>&1 &
done < "$cases"
wait
