#!/bin/bash

export MATHEMATICA_USERBASE="~/.Mathematica"
dT=12.5
dV=0

R=6
f=1

dir="dT-$dT-K-dV-$dV-mV"
if [ -d "$dir" ]; then echo "skipping $dir"; continue; fi

mkdir $dir
cd $dir

cp ../template.wls .

# adjust the relax.in parameters
sed -i "/!dT/s/!dT/$dT/" template.wls
sed -i "/!dV/s/!dV/$dV/" template.wls
sed -i "/!suffix/s/!suffix/\"-temp\"/" template.wls

echo running dV $dV
nice -14 math -script template.wls >& out.log

cd ..

name="dT-${dT}K-dV-${dV}mV"
path="/home/br414/FEMdata/graphitePdoped/dT-${dT}K-dV-${dV}mV/"
suffix="-sparse-linear.npy"
source ../.venv/bin/activate
for file in Q J solutions; do python ../csv2npy.py "${path}${file}.csv" 2>&1 > "nohup.${file}" & done
deactivate

ln -sfn "${path}solutions${suffix}" "../graphitePdopedResults/${name}.npy"
ln -sfn "${path}Q${suffix}" "../graphitePdopedResults/Q-${name}.npy"
ln -sfn "${path}J${suffix}" "../graphitePdopedResults/J-${name}.npy"
