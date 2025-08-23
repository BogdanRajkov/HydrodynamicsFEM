#!/bin/bash

export MATHEMATICA_USERBASE="~/.Mathematica"
dT=#dT
dV=#dV

R=6
f=1

dir="dT-$dT-K-dV-$dV-mV"
# if [ -d "$dir" ]; then echo "skipping $dir"; continue; fi

mkdir $dir
cd $dir

cp ../template.wls .
cp ../diffusive.wls .

# adjust the relax.in parameters
sed -i "/!dT/s/!dT/$dT/" template.wls
sed -i "/!dV/s/!dV/$dV/" template.wls
sed -i "/!suffix/s/!suffix/\"-temp\"/" template.wls

sed -i "/!dT/s/!dT/$dT/" diffusive.wls
sed -i "/!dV/s/!dV/$dV/" diffusive.wls
sed -i "/!suffix/s/!suffix/\"-temp\"/" diffusive.wls

echo running dV $dV
# nice -14 math -script template.wls >& out.log
# nice -14 math -script diffusive.wls >& diffusive.log

cd ..

name="dT-${dT}K-dV-${dV}mV"
path="/home/br414/FEMdata/graphite_undoped/dT-${dT}K-dV-${dV}mV/"
pathDiff="/home/br414/FEMdata/graphite_undopedDiffusive/dT-${dT}K-dV-${dV}mV/"
suffix="-sparse-linear.npy"
source ../.venv/bin/activate
# for file in Q J solutions; do python ../csv2npy.py "${path}${file}.csv" 2>&1 > "nohup.${file}" & done
# for file in Q J solutions; do python ../csv2npy.py "${pathDiff}${file}.csv" 2>&1 > "nohup.${file}" & done
deactivate

ln -sfn "${path}solutions${suffix}" "../graphiteUndopedResults/${name}.npy"
ln -sfn "${path}Q${suffix}" "../graphiteUndopedResults/Q-${name}.npy"
ln -sfn "${path}J${suffix}" "../graphiteUndopedResults/J-${name}.npy"
# ln -sfn "${pathDiff}solutions${suffix}" "../graphiteResults/diff-${name}.npy"
# ln -sfn "${pathDiff}Q${suffix}" "../graphiteResults/Qdiff-${name}.npy"
# ln -sfn "${pathDiff}J${suffix}" "../graphiteResults/Jdiff-${name}.npy"
