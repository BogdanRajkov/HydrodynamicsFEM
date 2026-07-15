#!/bin/bash

# for dV in 0
for dT in 0.1
do
for dV in 0 # 6 3 -3 -6
do

# adjust the relax.in parameters
cp run-mixed.sh run-mixed-$dT-$dV.sh
sed -i "/#dT/s/#dT/$dT/" run-mixed-$dT-$dV.sh
sed -i "/#dV/s/#dV/$dV/" run-mixed-$dT-$dV.sh
sed -i "/#U0/s/#U0/0/"   run-mixed-$dT-$dV.sh

# 
# cp run.sh run-$dT-$dV.sh
# sed -i "/#dT/s/#dT/$dT/" run-$dT-$dV.sh
# sed -i "/#dV/s/#dV/$dV/" run-$dT-$dV.sh
# sed -i "/#Ue0/s/#Ue0/0/"   run-$dT-$dV.sh
# sed -i "/#Up0/s/#Up0/0/"   run-$dT-$dV.sh


echo running dT $dT dV $dV
./run-mixed-$dT-$dV.sh > out-mixed-$dT-$dV.log &
# ./run-$dT-$dV.sh > out-$dT-$dV.log &

done
done
