#!/bin/bash -l

dT=0.025

R=6
f=1

for dV in 6 3 0 -3 -6
do

dir="dT-$dT-K-dV-$dV-mV"
if [ -d "$dir" ]; then echo "skipping $dir"; continue; fi

mkdir $dir
cd $dir

cp ../template.wls .
cp ../run.sh .

# adjust the template parameters
sed -i "/!dT/s/!dT/$dT/" template.wls
sed -i "/!dT/s/!dT/$dT/" run.sh
sed -i "/!dV/s/!dV/$dV/" template.wls
sed -i "/!dV/s/!dV/$dV/" run.sh
sed -i "/!suffix/s/!suffix/\"-temp\"/" template.wls

echo running dV $dV
sbatch run.sh

cd ..

done
