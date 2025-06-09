#!/bin/bash

export MATHEMATICA_USERBASE="~/.Mathematica/"
name=graphite
dT=10
dV=0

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
sed -i "/!name/s/!name/$name/" template.wls
sed -i "/!R/s/!R/$R/" template.wls
sed -i "/!factor/s/!factor/$f/" template.wls
sed -i "/!dT/s/!dT/$dT/" template.wls
sed -i "/!dV/s/!dV/$dV/" template.wls
sed -i "/!suffix/s/!suffix/\"-temp\"/" template.wls

echo running f $f R $R
nice -14 math -script template.wls >& out.log

cd ..
done
done
