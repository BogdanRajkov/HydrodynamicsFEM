#!/bin/bash

export MATHEMATICA_USERBASE="~/.Mathematica"
dT=#dT
dV=#dV
Ue0=#Ue0
Up0=#Up0

R=6
f=1

dir="dT-$dT-K-dV-$dV-mV-Ue0-$Ue0-Up0-$Up0"
if [ -d "$dir" ]; then echo "skipping $dir"; continue; fi

mkdir $dir
cd $dir

cp ../template.wls .
cp ../diffusive.wls .

# adjust the relax.in parameters
sed -i "/!dT/s/!dT/$dT/" template.wls
sed -i "/!dV/s/!dV/$dV/" template.wls
sed -i "/!Ue0/s/!Ue0/$Ue0/" template.wls
sed -i "/!Up0/s/!Up0/$Up0/" template.wls
sed -i "/!suffix/s/!suffix/\"-temp\"/" template.wls

sed -i "/!dT/s/!dT/$dT/" diffusive.wls
sed -i "/!dV/s/!dV/$dV/" diffusive.wls
sed -i "/!suffix/s/!suffix/\"-temp\"/" diffusive.wls

echo running dT $dT dV $dV Ue0 $Ue0 Up0 $Up0
nice -14 math -script template.wls >& out.log
# nice -14 math -script diffusive.wls >& diffusive.log

cd ..

name="dT-${dT}K-dV-${dV}mV-Ue0-${Ue0}-Up0-${Up0}"
path="/home/br414/FEMdata/graphite/dT-${dT}K-dV-${dV}mV-Ue0-${Ue0}-Up0-${Up0}/"
pathDiff="/home/br414/FEMdata/graphiteDiffusive/dT-${dT}K-dV-${dV}mV-Ue0-${Ue0}-Up0-${Up0}/"
suffix="-sparse-linear.npy"
source ../.venv/bin/activate
for file in Q J solutions; do python ../csv2npy.py "${path}${file}.csv" 2>&1 > "nohup.${file}" & done
# for file in Q J solutions; do python ../csv2npy.py "${pathDiff}${file}.csv" 2>&1 > "nohup.${file}" & done
deactivate

ln -sfn "${path}solutions${suffix}" "../graphiteResults/${name}.npy"
ln -sfn "${path}Q${suffix}" "../graphiteResults/Q-${name}.npy"
ln -sfn "${path}J${suffix}" "../graphiteResults/J-${name}.npy"
# ln -sfn "${pathDiff}solutions${suffix}" "../graphiteResults/diff-${name}.npy"
# ln -sfn "${pathDiff}Q${suffix}" "../graphiteResults/Qdiff-${name}.npy"
# ln -sfn "${pathDiff}J${suffix}" "../graphiteResults/Jdiff-${name}.npy"
