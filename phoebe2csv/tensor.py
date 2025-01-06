from typing import Any, Generic, Literal, Optional, TypeVar

import numpy as np
# from ase.io import read
from nptyping import Float, NDArray
from numpy import newaxis as new
from numpy.linalg import norm
from scipy.constants import e
from scipy.constants import e as eV
from scipy.constants import k as kb
from scipy.constants import hbar
from scipy.constants import physical_constants

bohrRadius = physical_constants["Bohr radius"][0]
# __all__ = ["calculate_specific_thermal_conductivity", "calculate_specific_viscosity"]

jsonDict = dict[str, Any]
parsedDict = dict[str, Any]

Rank = TypeVar("Rank", bound=Literal[0, 1, 2, 3, 4])
Dimension = TypeVar("Dimension")


class Tensor(Generic[Rank, Dimension]):
    unit: str
    rank: Rank
    dimension: Optional[Dimension]
    name: str
    components: NDArray[Any, Float]

    def __init__(
        self, rank: Rank, dimension: Optional[Dimension], unit: str, name: str = ""
    ):
        self.rank = rank
        self.dimension = dimension
        self.unit = unit
        self.name = name
        if not dimension and rank != 0:
            raise TypeError("Dimension must be specified for non-scalar quantities.")

    def load_from_jsonDict(
        self,
        phoebe_data: jsonDict,
        phoebe_name: str,
        phoebe_unit_name: str,
        phoebe_unit: Optional[str] = None,
        conversion_factor: float = 1,
    ) -> None:
        self.name = phoebe_name

        if not phoebe_unit:
            phoebe_unit = self.unit
        if (conversion_factor == 1 and phoebe_unit != self.unit) or (
            conversion_factor != 1 and phoebe_unit == self.unit
        ):
            print(f"WARNING: Double check conversion factor for {phoebe_name}")

        components = phoebe_data[phoebe_name]
        # annoying edge case, Phoebe can do multiple calculations at once
        # so in some output files, each tensor is nested within a list
        # where only one calculation is done, there is a temperature entry
        # where there are multiples, the entry is temperature_s_
        # TODO: NumCalc > 1
        if "temperatures" in phoebe_data.keys():
            components = components[0]
        else:
            assert "temperature" in phoebe_data.keys()
        if phoebe_unit != phoebe_data[phoebe_unit_name]:
            raise ValueError(
                "The assumed Phoebe unit doesn't match Phoebe output for", phoebe_name
            )

        self.components = np.array(components)
        self.components *= conversion_factor
        assert self.rank == len(self.components.shape)
        self.adjust_no_dimensions()

    def adjust_no_dimensions(self):
        if self.rank == 0:  # scalar, no further checks
            return
        # mypy complains without this, should be true when rank>0
        assert isinstance(self.dimension, int)

        curr_dim = self.components.shape[0]
        if self.components.shape != (curr_dim,) * self.rank:
            raise ValueError("Non-homogeneous dimensions in", self.name)
        if curr_dim < self.dimension:
            raise ValueError("Expected at least", self.dimension, "dims, got", curr_dim)
        if curr_dim > self.dimension:
            # remove dimensions from the end (z-axis)
            # TODO: allow removal of x or y axis instead
            self.components = self.components[(slice(self.dimension),) * self.rank]

    def get_isotropic_form(self, thresh: float = 1e-2, warn: bool = True) -> "Tensor":
        out_tensor = Tensor(self.rank, self.dimension, self.unit, self.name)

        if self.rank == 0:
            # all scalars are isotropic
            out_tensor.components = self.components.copy()
            return out_tensor

        assert isinstance(self.dimension, int)
        if self.rank == 1:
            # there isn't really such a thing as an isotropic vector
            # these vectors are actually the eigenvalues of a matrix
            # and for an isotropic _matrix_ all eigenvalues are equal
            avg = np.average(self.components)
            new_components = avg * np.ones(self.dimension)
            min_comp = avg

        elif self.rank == 2:
            # want the matrix to be proportional to the identity
            avg = np.trace(self.components) / self.dimension
            new_components = avg * np.identity(self.dimension)
            min_comp = avg

        elif self.rank == 4:
            # the most general rank-4 isotropic tensor has the form
            # T(i,j,k,l)=a*d(i,j)*d(k,l)+b*d(i,k)*d(j,l)+c*d(i,l)*d(j,k)
            # so the iiii entries will be equal to a+b+c, and iijj for i!=j will be equal to a, etc.
            # and all the other entries vanish
            # the equations for a,b,c below follow from a least squares fit where each component
            # is given an equal weight
            iiii_mask, iijj_mask, ijij_mask, ijji_mask = np.zeros(
                (4,) + self.components.shape, dtype=bool
            )
            for i in range(self.dimension):
                for j in range(self.dimension):
                    if i == j:
                        iiii_mask[i, i, i, i] = True
                    else:
                        iijj_mask[i, i, j, j] = True
                        ijij_mask[i, j, i, j] = True
                        ijji_mask[i, j, j, i] = True

            # this is boolean array indexing, look it up in numpy docs
            iiii_avg = np.average(self.components[iiii_mask])
            ijij_avg = np.average(self.components[ijij_mask])
            iijj_avg = np.average(self.components[iijj_mask])
            ijji_avg = np.average(self.components[ijji_mask])

            a = (3 * iijj_avg + iiii_avg - ijij_avg - ijji_avg) / 4  # type: ignore
            b = (3 * ijij_avg + iiii_avg - iijj_avg - ijji_avg) / 4  # type: ignore
            c = (3 * ijji_avg + iiii_avg - iijj_avg - ijij_avg) / 4  # type: ignore

            new_components = np.zeros_like(self.components)
            new_components[iiii_mask] = a + b + c
            new_components[iijj_mask] = a
            new_components[ijij_mask] = b
            new_components[ijji_mask] = c

            min_comp = min(a, b, c)

        elif self.rank != 0:
            raise NotImplementedError

        error = np.max(abs(self.components - new_components))
        assert isinstance(min_comp, float)
        assert isinstance(error, float)
        if error > thresh * min_comp and warn:
            print(
                f"WARNING: {self.name} is non-isotropic!"
            )
            print("original:")
            print(self.components)
            print("new:")
            print(new_components)

        out_tensor.components = new_components
        return out_tensor

    @classmethod
    def _num_to_str(cls, input: NDArray | float, fmt, precision=5) -> str:
        # TODO: add an actual precision option            

        exp_form = f"{float(input):.{precision}e}"
        if fmt == "OpenFOAM":
            return exp_form
        
        if fmt == "Mathematica":
            return exp_form.replace("e", "*10^(") + ")"
        
        raise NotImplementedError("The output format must be either 'Mathematica' or 'OpenFOAM'!")

    @classmethod
    def _components_to_str(cls, components: NDArray, fmt) -> str:
        if fmt == "Mathematica":
            open_brace, close_brace, delimiter = "{", "}", ", "
        elif fmt == "OpenFOAM":
            open_brace, close_brace, delimiter = "(", ")", " "
        else:
            raise NotImplementedError("The output format must be either 'Mathematica' or 'OpenFOAM'!")

        # if we've reached a single number -- base case for recursion
        if not np.iterable(components):
            return Tensor._num_to_str(components, fmt=fmt)

        # OpenFOAM has a stupid input format
        # see https://www.openfoam.com/documentation/guides/latest/doc/openfoam-guide-input-types.html
        if fmt == "OpenFOAM":
            components = components.flatten()

        # string of a multidimensional array = 
        # concatenation of strings of all lower-dimensional entries
        out: str = open_brace
        for el in components:
            out += Tensor._components_to_str(el, fmt=fmt)
            out += delimiter
        out = out[: -len(delimiter)]
        out += close_brace

        return out

# shorthand type names
Scalar = Tensor[Literal[0], Any]
Vector = Tensor[Literal[1], Any]
Tij = Tensor[Literal[2], Any]
Tijkl = Tensor[Literal[4], Any]


# WARNING: THIS CHANGES THE TENSOR, REDUCING IT TO THE ISOTROPIC FORM FIRST
def get_isotropic_components(tensor: Tijkl) -> tuple[Scalar, Scalar, Scalar]:
    isotropic = tensor.get_isotropic_form()

    ijij = Tensor(0, None, isotropic.unit, isotropic.name+"_ijij")
    ijij.components = np.array(isotropic.components[0, 1, 0, 1])

    iijj = Tensor(0, None, isotropic.unit, isotropic.name+"_iijj")
    iijj.components = np.array(isotropic.components[0, 0, 1, 1])

    ijji = Tensor(0, None, isotropic.unit, isotropic.name+"_ijji")
    ijji.components = np.array(isotropic.components[0, 1, 1, 0])  

    return ijij, iijj, ijji  
    

def bosePopulation(E, T):
    if E <= 0:
        print(E,T)
        raise ValueError("Non-positive energy in Bose factor!")
    
    return 1 / (np.exp(E / (kb * T)) - 1)


def fermiPopulation(E_minus_mu, T):
    return 1 / (np.exp((E_minus_mu)/(kb*T)) + 1)


def populationFactor(particleType, E, T):
    if particleType == "electron":
        f = fermiPopulation(E, T)
        return f * (1-f)
    if particleType == "phonon":
        n = bosePopulation(E, T)
        return n * (1+n)
    raise ValueError


def parse_bandstructure_data(phoebe_data: jsonDict) -> jsonDict:

    out = {}

    # check input units are as expected
    assert phoebe_data["particleType"] in ("electron", "phonon")
    # assert phoebe_data["chemicalPotentialUnit"] == "eV"
    assert phoebe_data["volumeUnit"] == "Bohr^3"
    assert phoebe_data["energyUnit"] in ("eV", "meV")
    assert phoebe_data["velocityUnit"] == "m/s"
    assert phoebe_data["distanceUnit"] == "Bohr"

    # convert to SI units
    volumeConversion = bohrRadius**3
    energyConversionToJ = eV
    if phoebe_data["energyUnit"] == "meV":
        energyConversionToJ /= 1000

    out["particleType"] = phoebe_data["particleType"]
    # if out["particleType"] == "electron":
    #     out["chemicalPotential"] = phoebe_data["chemicalPotentials"][0] * eV
    # else:
    #     out["chemicalPotential"] = None
    out["chemicalPotential"] = None
    out["unitCellVolume"] = phoebe_data["unitCellVolume"] * volumeConversion
    energies = np.concatenate([np.array(x) for x in phoebe_data["energies"][0]]) * energyConversionToJ
    velocities = np.concatenate([np.array(x) for x in phoebe_data["velocities"][0]])
    wavevectors = np.concatenate(
        [np.array([x]*len(y)) for x,y in zip(phoebe_data["wavevectorsWignerSeitzCartesian"],phoebe_data["velocities"][0])]
        ) / bohrRadius

    # check shape
    no_states, no_dim_in = velocities.shape
    assert energies.shape == (no_states,)
    assert wavevectors.shape == (no_states, no_dim_in)

    out["no_points"] = len(phoebe_data["wavevectorsWignerSeitzCartesian"])
    out["energies"], out["velocities"], out["wavevectors"] = \
        energies, velocities, wavevectors

    return out


# compute ballistic contributions to transport coefficients
def calculate_specific_ballistic_contributions(
    bandstructure_data: parsedDict, T: float, mu: float, no_dim: Dimension = 3
) -> dict[str, Tensor]:

    particleType, V, energies, velocities, wavevectors = (
        bandstructure_data[x]
        for x in ("particleType", "unitCellVolume", "energies", "velocities", "wavevectors")
    )
    no_states, no_dim_in = velocities.shape

    prefix = "ballisticSpecific"
    prefix += "Electron" if particleType == "electron" else "Phonon"

    # initialise tensors
    K = Tensor(2, no_dim, "W / m^2 / K", prefix + "ThermalConductivity")
    K.components = np.zeros((no_dim_in,) * 2)
    M = Tensor(4, no_dim, "Pa s / m", prefix + "Viscosity")
    M.components = np.zeros((no_dim_in,) * 4)
    F = Tensor(2, no_dim, "m/s", prefix + "MomentumDissipationRate")
    F.components = np.zeros((no_dim_in,) * 2)
    specMom = np.zeros(no_dim_in)
    tensors: list[Tensor] = [K, M, F]
    if particleType == "electron":
        R = Tensor(2, no_dim, "", "ballisticSpecificElectricalConductivity")
        R.components = np.zeros((no_dim_in,) * 2)
        A = Tensor(2, no_dim, "", "ballisticSpecificPeltierCoefficient")
        A.components = np.zeros((no_dim_in,) * 2)
        sS = Tensor(2, no_dim, "", "ballisticSpecificSigmaSeebeckCoefficient")
        sS.components = np.zeros((no_dim_in,) * 2)
        tensors += [R, A, sS]

    for it, q in enumerate(wavevectors):
        E, v = energies[it], velocities[it]
        # skip acoustic phonons with -ve energy
        if particleType == "phonon" and E < 0 and abs(E) < 1e-7*eV:
            continue
        if particleType == "electron":
            # E -= bandstructure_data["chemicalPotential"]
            E -= mu * eV
        # modes with v=0 don't contribute to transport
        velmod = norm(v)
        if velmod == 0.0:
            continue

        popFactor = populationFactor(particleType, E, T)

        # expressions are taken either from PRX 2020, or from Bogdan's notes
        K.components += E**2 * popFactor * v[:, new] * v[new, :] / velmod
        M.components += (
            q[:, new, new, new] * v[new, :, new, new] * 
            q[new, new, :, new] * v[new, new, new, :] * popFactor / velmod
        )
        specMom += q ** 2 * popFactor
        F.components += q[:, new] * q[new, :] * popFactor * velmod
        if particleType == "electron":
            R.components += popFactor * v[:, new] * v[new, :] / velmod
            A.components += E * popFactor * v[:, new] * v[new, :] / velmod
            sS.components += E * popFactor * v[:, new] * v[new, :] / velmod

    # normalisation factors
    no_points = bandstructure_data["no_points"]
    if particleType == "electron":
        print("reminder that spin-degeneracy is assumed")
        no_points /= 2
    K.components /= V * kb * T**2 * no_points
    M.components *= hbar**2 / V / (kb * T) / no_points
    specMom *= hbar**2 / (kb * T) / V / no_points
    F.components *= hbar**2 / V / (kb * T) / no_points
    F.components /= np.sqrt(specMom[new, :] * specMom[:, new])
    if particleType == "electron":
        R.components *= e ** 2 / (kb*T) / V / no_points
        A.components *= (e/(kb*T))**2 / V / no_points * T
        sS.components *= (e/(kb*T))**2 / V / no_points

    for it, t in enumerate(tensors):
        t.adjust_no_dimensions()

    out: dict[str, Tensor] = {}
    for t in tensors:
        out[t.name] = t.get_isotropic_form()

    return out
