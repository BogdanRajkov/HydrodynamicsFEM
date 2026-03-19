#!/bin/bash

# adjust the relax.in parameters
cp run.sh run-T.sh
sed -i "/#dT/s/#dT/0.1/" run-T.sh
sed -i "/#dV/s/#dV/-1/" run-T.sh
sed -i "/#Ue0/s/#Ue0/0/" run-T.sh
sed -i "/#Up0/s/#Up0/0/" run-T.sh

echo running T
./run-T.sh > out-T.log &

# cp run.sh run-el.sh
# sed -i "/#dT/s/#dT/0/" run-el.sh
# sed -i "/#dV/s/#dV/0/" run-el.sh
# sed -i "/#Ue0/s/#Ue0/1/" run-el.sh
# sed -i "/#Up0/s/#Up0/0/" run-el.sh
# 
# echo running el
# ./run-el.sh > out-el.log &
# 
# cp run.sh run-ph.sh
# sed -i "/#dT/s/#dT/0/" run-ph.sh
# sed -i "/#dV/s/#dV/0/" run-ph.sh
# sed -i "/#Ue0/s/#Ue0/0/" run-ph.sh
# sed -i "/#Up0/s/#Up0/1/" run-ph.sh
# 
# echo running ph
# ./run-ph.sh > out-ph.log &
