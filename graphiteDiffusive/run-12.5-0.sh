#!/bin/bash

export MATHEMATICA_USERBASE="~/.Mathematica"
dT=12.5
dV=0

R=6
f=1

dir="dT-$dT-K-dV-$dV-mV"
# if [ -d "$dir" ]; then echo "skipping $dir"; continue; fi

# mkdir $dir
cd $dir

cp ../diffusive.wls .

# adjust the relax.in parameters
sed -i "/!dT/s/!dT/$dT/" diffusive.wls
sed -i "/!dV/s/!dV/$dV/" diffusive.wls
sed -i "/!suffix/s/!suffix/\"-temp\"/" diffusive.wls

echo running dT $dT dV $dV
# nice -14 math -script diffusive.wls >& diffusive.log

cd ..

name="dT-${dT}K-dV-${dV}mV-Ue0-${Ue0}-Up0-${Up0}"
pathDiff="/home/br414/FEMdata/graphiteDiffusive/dT-${dT}K-dV-${dV}mV/"
suffix="-sparse-linear.npy"
source ../.venv/bin/activate
for file in Q J solutions; do python ../csv2npy.py "${pathDiff}${file}.csv" 2>&1 > "nohup.${file}" & done
deactivate

ln -sfn "${pathDiff}solutions${suffix}" "../graphiteResults/diff-${name}.npy"
ln -sfn "${pathDiff}Q${suffix}" "../graphiteResults/Qdiff-${name}.npy"
ln -sfn "${pathDiff}J${suffix}" "../graphiteResults/Jdiff-${name}.npy"
