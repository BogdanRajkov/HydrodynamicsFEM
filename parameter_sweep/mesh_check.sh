#!/bin/bash

dT=0
dV=0.005

for f in 0.2 0.5 1 2 5
 do
for R in 1 2 6
 do

dir="mesh-check/R-$R-f-$f"
if [ -d "$dir" ]; then echo "skipping $dir"; continue; fi

mkdir $dir
cd $dir

cp ../../mesh_tmplt.wls .

# adjust the relax.in parameters
sed -i "/!R/s/!R/$R/" mesh_tmplt.wls
sed -i "/!factor/s/!factor/$f/" mesh_tmplt.wls
sed -i "/!dT/s/!dT/$dT/" mesh_tmplt.wls
sed -i "/!dV/s/!dV/$dV/" mesh_tmplt.wls
sed -i "/!suffix/s/!suffix/\"-voltage\"/" mesh_tmplt.wls

echo running f $f R $R
math -script mesh_tmplt.wls >& out.log
# nice -19 math -script mesh_tmplt.wls >& out.log

cd ..
cd ..
done
done
