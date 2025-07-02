#!/bin/bash

export MATHEMATICA_USERBASE="~/.Mathematica"
dT=0.025

R=6
f=1

for dV in 6
do

dir="dT-$dT-K-dV-$dV-mV"
if [ -d "$dir" ]; then echo "skipping $dir"; continue; fi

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
nice -14 math -script template.wls >& out.log
nice -14 math -script diffusive.wls >& diffusive.log

cd ..

path="/home/br414/FEMdata/graphite/dT-${dT}K-dV-${dV}mV/"
pathDiff="/home/br414/FEMdata/graphiteDiffusive/dT-${dT}K-dV-${dV}mV/"
suffix="-sparse-linear.npy"
source ../.venv/bin/activate
for name in Q J solutions; do python ../csv2npy.py "${path}${name}.csv" 2>&1 > "nohup.${name}" & done
for name in Q J solutions; do python ../csv2npy.py "${pathDiff}${name}.csv" 2>&1 > "nohup.${name}" & done
deactivate

done
