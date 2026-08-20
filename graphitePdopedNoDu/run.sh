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

# adjust the relax.in parameters
sed -i "/!dT/s/!dT/$dT/" template.wls
sed -i "/!dV/s/!dV/$dV/" template.wls
sed -i "/!Ue0/s/!Ue0/$Ue0/" template.wls
sed -i "/!Up0/s/!Up0/$Up0/" template.wls
sed -i "/!suffix/s/!suffix/\"-temp\"/" template.wls

echo running dT $dT dV $dV Ue0 $Ue0 Up0 $Up0
nice -14 math -script template.wls >& out.log

cd ..

name="dT-${dT}K-dV-${dV}mV-Ue0-${Ue0}-Up0-${Up0}"
path="/home/br414/FEMdata/graphitePdopedNoDu/dT-${dT}K-dV-${dV}mV-Ue0-${Ue0}-Up0-${Up0}/"
suffix="-sparse-linear.npy"
source ../.venv/bin/activate
for file in Q J solutions; do python ../csv2npy.py "${path}${file}.csv" 2>&1 > "nohup.${file}" & done
deactivate

ln -sfn "${path}solutions${suffix}" "../graphitePdopedNoDuResults/${name}.npy"
ln -sfn "${path}Q${suffix}" "../graphitePdopedNoDuResults/Q-${name}.npy"
ln -sfn "${path}J${suffix}" "../graphitePdopedNoDuResults/J-${name}.npy"
