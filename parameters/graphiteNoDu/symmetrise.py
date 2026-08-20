import numpy as np

f = open("effective_coefficients.csv")
lines = f.readlines()
visc = np.empty((3, 16))
it = 0
for line in lines:
    if len(line.split('"')) == 1:
        continue
    data = line.split('"')[1]
    data = data.translate(str.maketrans("", "", "{}) "))
    data = data.replace("*10^(", "e")
    if len(data) > 100:
        print(data)
        visc[it] = np.fromstring(data, sep=",")
        it += 1
visc = visc.reshape((3, 2, 2, 2, 2))
print(visc)
visc = (visc + np.einsum("ijklm -> ijkml", visc))/2
print(visc)

