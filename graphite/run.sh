#!/bin/bash -l
#SBATCH --partition=genx
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=192G
#SBATCH --time=8:00:00

dT=!dT
dV=!dV

module purge
module load mathematica

export MATHEMATICA_USERBASE="~/.Mathematica"
# math -script template.wls

path="/mnt/home/brajkov/ceph/graphiteFEM/lowPrecision/dT-${dT}K-dV-${dV}mV/"
# for name in Q J solutions; do python /mnt/home/brajkov/MomentumContributionFEM/csv2npy.py "${path}${name}.csv"; done

ln -s "${path}solutions.npy" "../../graphiteResults/dT-${dT}K-dV-${dV}mV.npy"
# cp "${path}Q.npy" "../../graphiteResults/dT-${dT}K-dV-${dV}mV-ballLength-0.26um-Q.npy"
# cp "${path}J.npy" "../../graphiteResults/dT-${dT}K-dV-${dV}mV-ballLength-0.26um-J.npy"

