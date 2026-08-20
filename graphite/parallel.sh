#!/bin/bash

# for dV in 0
for dT in 0.1
do
for dV in -1 # 6 3 -3 -6
do

# adjust the relax.in parameters
cp run.sh run-$dT-$dV.sh
sed -i "/#dT/s/#dT/$dT/" run-$dT-$dV.sh
sed -i "/#dV/s/#dV/$dV/" run-$dT-$dV.sh
sed -i "/#Ue0/s/#Ue0/0/"   run-$dT-$dV.sh
sed -i "/#Up0/s/#Up0/0/"   run-$dT-$dV.sh

echo running dT $dT dV $dV
./run-$dT-$dV.sh > out-$dT-$dV.log &

done
done
