#!/bin/bash

export MATHEMATICA_USERBASE="./scratch"
dT=0
dV=0.005

for f in 0.2 0.5 1 2 5
 do
for R in 1 2 6
 do

dir="R-$R-f-$f"
if [ -d "$dir" ]; then echo "skipping $dir"; continue; fi

mkdir $dir
cd $dir

cp ../template.wls .

# adjust the relax.in parameters
sed -i "/!R/s/!R/$R/" template.wls
sed -i "/!factor/s/!factor/$f/" template.wls
sed -i "/!dT/s/!dT/$dT/" template.wls
sed -i "/!dV/s/!dV/$dV/" template.wls
sed -i "/!suffix/s/!suffix/\"-voltage\"/" template.wls

echo running f $f R $R
nice -14 math -script template.wls >& out.log

cd ..
done
done
