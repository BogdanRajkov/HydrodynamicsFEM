#!/bin/bash

export MATHEMATICA_USERBASE="~/.Mathematica"
dT=1.5

R=6
f=1

for dV in 6
do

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

path="/scratch/br414/MomContribFEM/graphiteApr25ViscosityFix/dT-${dT}K-dV-${dV}mV/"
for name in Q J solutions; do python ../csv2npy.py "${path}${name}.csv"; done

cp "${path}solutions.npy" "../graphiteApr25ResultsViscosityFix/dT-${dT}K-dV-${dV}mV-ballLength-0.26um.npy"
cp "${path}Q.npy" "../graphiteApr25ResultsViscosityFix/dT-${dT}K-dV-${dV}mV-ballLength-0.26um-Q.npy"
cp "${path}J.npy" "../graphiteApr25ResultsViscosityFix/dT-${dT}K-dV-${dV}mV-ballLength-0.26um-J.npy"

done
