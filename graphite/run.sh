#!/bin/bash

export MATHEMATICA_USERBASE="~/.Mathematica"
dT=#dT
dV=#dV
Ue0=#Ue0
Up0=#Up0

dir="dT-${dT}K-dV-${dV}mV-Ue0-$Ue0-Up0-$Up0"
if [ -d "$dir" ]; then echo "skipping $dir"; exit; fi

mkdir $dir
cd $dir

cp ../template.wls .
cp ../diffusive.wls .

# adjust the relax.in parameters
sed -i "/!dT/s/!dT/$dT/" template.wls
sed -i "/!dV/s/!dV/$dV/" template.wls
sed -i "/!Ue0/s/!Ue0/$Ue0/" template.wls
sed -i "/!Up0/s/!Up0/$Up0/" template.wls

sed -i "/!dT/s/!dT/$dT/" diffusive.wls
sed -i "/!dV/s/!dV/$dV/" diffusive.wls

echo running dT $dT dV $dV Ue0 $Ue0 Up0 $Up0
nice -14 math -script template.wls >& out.log
# nice -14 math -script diffusive.wls >& diffusive.log

cd ..

name="graphite"
path="/home/br414/FEMdata/${name}/${dir}/"
pathDiff="/home/br414/FEMdata/${name}Diffusive/${dir}/"
suffix="-sparse-linear.npy"
source ../.venv/bin/activate
for file in Q J solutions; do python ../csv2npy.py "${path}${file}.csv" 2>&1 > "nohup.${file}" & done
# for file in Q J solutions; do python ../csv2npy.py "${pathDiff}${file}.csv" 2>&1 > "nohup.${file}" & done
deactivate

ln -sfn "${path}solutions${suffix}" "../${name}Results/${dir}.npy"
ln -sfn "${path}Q${suffix}" "../${name}Results/Q-${dir}.npy"
ln -sfn "${path}J${suffix}" "../${name}Results/J-${dir}.npy"
# ln -sfn "${pathDiff}solutions${suffix}" "../${name}Results/diff-${dir}.npy"
# ln -sfn "${pathDiff}Q${suffix}" "../${name}Results/Qdiff-${dir}.npy"
# ln -sfn "${pathDiff}J${suffix}" "../${name}Results/Jdiff-${dir}.npy"
