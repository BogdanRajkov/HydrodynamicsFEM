from typing import Any

import numpy as np
from numpy import newaxis as new
from numpy.linalg import norm, inv
from numpy.typing import NDArray
from scipy.constants import e as eV
from scipy.constants import k as kb
from scipy.constants import e, hbar

from tensor import Tensor
import tensor


jsonDict = dict[str, Any]
parsedDict = dict[str, Any]


def get_viscosity_principal_components(v: Tensor) -> np.ndarray:
    dim = v.dimension
    vc = v.components
    a, b, c = vc[0, 0, 1, 1], vc[0, 1, 0, 1], vc[0, 1, 1, 0]
    return np.array((a + (b+c)/dim, (b+c)/2, (b-c)/2))


def viscosity_from_principal_components(principal_comp: np.ndarray, no_dim: int) -> Tensor:
    vol, shr, rot = principal_comp
    v = Tensor(4, no_dim, "Pa s", "Viscosity")
    v.components = np.zeros((no_dim,) * 4)


    iijj, ijij, ijji = np.zeros(
        (3,) + v.components.shape, dtype=bool
    )
    for i in range(no_dim):
        for j in range(no_dim):
            iijj[i, i, j, j] = True
            ijij[i, j, i, j] = True
            ijji[i, j, j, i] = True

    v.components[iijj] += vol - 2*shr/no_dim
    v.components[ijij] += shr + rot
    v.components[ijji] += shr - rot

    return v


def matthiessen(a: Tensor, b: Tensor) -> NDArray[np.float64]:
    out = inv(inv(a.components) + inv(b.components))
    return out  # type: ignore


# compute ballistic contributions to transport coefficients
def calculate_specific_ballistic_contributions(
    bandstructure_data: parsedDict, T: float, mu: float, no_dim: int = 3
) -> dict[str, Tensor]:
    # Calculate specific ballistic transport coefficients.
    # Returns a dict of calculated transport coefficients.
    # For phonons, this includes the thermal conductivity and viscosity
    # For electrons, also includes electrical conductivity, sigmaS, and alpha.

    particleType, V, energies, velocities, wavevectors = (
        bandstructure_data[x]
        for x in ("particleType", "unitCellVolume", "energies", "velocities", "wavevectors")
    )
    no_states, no_dim_in = velocities.shape
    
    prefix = particleType

    # initialise tensors
    K = Tensor(2, no_dim, "W / m^2 / K", prefix + "ThermalConductivity")
    K.components = np.zeros((no_dim_in,) * 2)
    M = Tensor(4, no_dim, "Pa s / m", prefix + "Viscosity")
    M.components = np.zeros((no_dim_in,) * 4)
    # F = Tensor(2, no_dim, "m/s", prefix + "MomentumDissipationRate")
    # F.components = np.zeros((no_dim_in,) * 2)
    specMom = np.zeros(no_dim_in)
    tensors: list[Tensor] = [K, M]  # , F]
    if particleType == "electron":
        R = Tensor(2, no_dim, "", "electronElectricalConductivity")
        R.components = np.zeros((no_dim_in,) * 2)
        # A = Tensor(2, no_dim, "", "peltierCoefficient")
        # A.components = np.zeros((no_dim_in,) * 2)
        sS = Tensor(2, no_dim, "", "electronSigmaS")
        sS.components = np.zeros((no_dim_in,) * 2)
        tensors += [R, sS]

    for it, q in enumerate(wavevectors):
        E, v = energies[it], velocities[it]
        # skip acoustic phonons with -ve energy
        if particleType == "phonon" and E < 0 and abs(E) < 1e-7*eV:
            continue
        if particleType == "electron":
            # E -= bandstructure_data["chemicalPotential"]
            E -= mu * eV
        # modes with v=0 don't contribute to transport
        # we skip them to avoid dividing by zero later on
        velmod = norm(v)
        if velmod == 0.0:
            continue

        popFactor = tensor.populationFactor(particleType, E, T)

        # expressions are taken either from PRX 2020, or from Bogdan's notes
        K.components += E**2 * popFactor * v[:, new] * v[new, :] / velmod
        M.components += (
            q[:, new, new, new] * v[new, :, new, new] * 
            q[new, new, :, new] * v[new, new, new, :] * popFactor / velmod
        )
        specMom += q ** 2 * popFactor
        # F.components += q[:, new] * q[new, :] * popFactor * velmod
        if particleType == "electron":
            R.components += popFactor * v[:, new] * v[new, :] / velmod  # type:ignore
            # A.components += E * popFactor * v[:, new] * v[new, :] / velmod
            sS.components += E * popFactor * v[:, new] * v[new, :] / velmod  # type:ignore

    # normalisation factors
    no_points = bandstructure_data["no_points"]
    if particleType == "electron":
        # print("reminder that spin-degeneracy is assumed")
        no_points /= 2
    K.components /= V * kb * T**2 * no_points
    M.components *= hbar**2 / V / (kb * T) / no_points
    specMom *= hbar**2 / (kb * T) / V / no_points
    # F.components *= hbar**2 / V / (kb * T) / no_points
    # F.components /= np.sqrt(specMom[new, :] * specMom[:, new])
    if particleType == "electron":
        R.components *= e ** 2 / (kb*T) / V / no_points  # type:ignore
        # A.components *= (e/(kb*T)) / V / no_points
        sS.components *= - (e/(kb*T**2)) / V / no_points  # type:ignore

    for it, t in enumerate(tensors):
        t.adjust_no_dimensions()

    # print("Reminder: ballistic coefficients are assumed to be isotropic!")
    out: dict[str, Tensor] = {}
    for t in tensors:
        out[t.name] = t.get_isotropic_form()

    return out


def calculate_effective_transport_coefficients(
    bulk: dict[str, Tensor], spec_ball: dict[str, Tensor],
    sample_size: float, is_dense: bool
) -> dict[str, Tensor]:
    # All expressions for effective coefficients should be given in
    # an Appendix of https://arxiv.org/abs/2503.07560

    dim: Any = bulk["phononThermalConductivity"].dimension
    effective: dict[str, Tensor] = {}

    if is_dense:
        sample_size /= 2
    ballistic = spec_ball
    for coeff in ballistic.values():
        coeff.components *= sample_size

    # print("Ballistic conductivities:")
    # for k, v in ballistic.items():
    #     if "Thermal" in k:
    #         print(f"{k}\t{v.num:.3f}")
    # print("-"*20)

    # print("Bulk conductivities:")
    # for k, v in bulk.items():
    #     if "Thermal" in k:
    #         print(f"{k}\t{v.num:.3f}")
    # print("-"*20)

    # kappa -- thermal conductivity
    effective["thermalConductivity"] = Tensor(rank=2, dimension=dim, unit="W / m / K")
    kappa_el = matthiessen(
        bulk["electronThermalConductivity"], 
        ballistic["electronThermalConductivity"]
    )
    kappa_ph = matthiessen(
        bulk["phononThermalConductivity"], 
        ballistic["phononThermalConductivity"]
    )
    # print(bulk["phononThermalConductivity"].components)
    # print("Thermal conductivities: el and ph")
    # print(kappa_el)
    # print(kappa_ph)
    effective["thermalConductivity"].components = kappa_el + kappa_ph

    # sigma -- electrical conductivity
    effective["electricalConductivity"] = Tensor(rank=2, dimension=dim, unit="S / m")
    effective["electricalConductivity"].components = matthiessen(
        bulk["electronElectricalConductivity"],
        ballistic["electronElectricalConductivity"]
    )
    # print("Electrical conductivity: el only")
    # print(bulk["electronElectricalConductivity"].components)
    # print(ballistic["electronElectricalConductivity"].components)
    # print(effective["electricalConductivity"].components)

    # sigmaS -- Seebeck coefficient
    # print("SigmaS:---------------------------")
    # print(f"{bulk['electronSigmaS'].components=}")
    # print(f"{ballistic['electronSigmaS'].components=}")
    # print(f"{bulk['crossSigmaS'].components=}")
    effective["sigmaS"] = Tensor(rank=2, dimension=dim, unit="A / m / K")
    electronSigmaS = matthiessen(
        bulk["electronSigmaS"],
        ballistic["electronSigmaS"]
    )
    crossSigmaS = bulk["crossSigmaS"].components * kappa_ph / bulk["phononThermalConductivity"].components[0,0]
    effective["sigmaS"].components = electronSigmaS + crossSigmaS

    # viscosities -- Matthiessen on principal components
    effective["electronViscosity"] = viscosity_from_principal_components(
        (get_viscosity_principal_components(bulk["electronViscosity"]) ** (-1) + 
         get_viscosity_principal_components(ballistic["electronViscosity"]) ** (-1)) ** (-1), 
        dim)
    effective["phononViscosity"] = viscosity_from_principal_components(
        (get_viscosity_principal_components(bulk["phononViscosity"]) ** (-1) + 
         get_viscosity_principal_components(ballistic["phononViscosity"]) ** (-1)) ** (-1), 
        dim)
    effective["crossViscosity"] = bulk["crossViscosity"]

    return effective
