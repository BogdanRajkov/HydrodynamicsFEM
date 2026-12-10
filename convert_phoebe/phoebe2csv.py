#!/usr/bin/python3
# TODO: electron only

import argparse
import csv
import json
from typing import Any, Literal

import numpy as np

from tensor import Dimension, Tensor
import tensor
import ballistic_corrections

from scipy.constants import e as eV

jsonDict = dict[str, Any]

# Tensor types - should make the code easier to read
Scalar = Tensor[Literal[0], Any]
Vector = Tensor[Literal[1], Any]
Tij = Tensor[Literal[2], Any]
Tijkl = Tensor[Literal[4], Any]

length_units = {"m": 1, "mm": 1e-3, "mum":1e-6, "um": 1e-6, "µm": 1e-6, "nm": 1e-9}


def parse_input_file(path: str) -> dict[str, Any]:
    # Parses the input file from *path*.
    # Returns a dictionary with options
    out: dict[str, Any] = {}
    filenames = [
        "prefix",
        "transport_coefficients",
        "real_space_coefficients",
        "viscosity",
        "electron_bandstructure",
        "phonon_bandstructure"
    ]
    option_names = [
        "dimension",
        "momentum",
        "isotropic",
        "outdir",
        "is_dense"
    ]
    numeric_names = ["sample_size"]
    with open(path, "r") as file:
        lines = file.readlines()

    for line in lines:
        line = line.split("#")[0]
        words = line.split()
        if len(words) == 0:
            continue
        # elif len(words) == 2:
        #     name, value = words
        elif len(words) == 3 and words[1] == "=":
            name, _, value = words
        elif len(words) == 4 and words[1] == "=":
            name, _, value, unit = words
            value = value, unit
        else:
            raise ValueError(f"Parser confused by line {line}.")

        if name not in filenames + option_names + numeric_names:
            raise ValueError(f"Unknown argument {name}.")
        
        out[name] = value

    for filename in filenames:
        if filename == "prefix":
            continue
        if filename not in out.keys():
            raise ValueError(f"Path to {filename} must be specified in the input file.")

    for option in out.keys():
        if option in filenames or option == "outdir":
            path = out[option]
            assert path[0] == path[-1] and path[0] in ("'", '"')
            out[option] = path[1:-1]
        elif option in ("isotropic", "momentum", "is_dense"):
            value = out[option]
            if value in ("True", "true", "T"):
                out[option] = True
            else:
                out[option] = False
        elif option in ("dimension"):
            out[option] = int(out[option])
        elif option in ("sample_size"):
            value, unit = out[option]
            out[option] = float(value)
            if unit not in length_units.keys():
                raise ValueError("Unknown unit!")
            out[option] *= length_units[unit]
        else:
            raise RuntimeError(f"Bogdan forgot to parse {option}!")

    if "prefix" not in out.keys():
        return out

    for filename in filenames + ["outdir"]:
        if filename == "prefix":
            continue
        out[filename] = out["prefix"] + "/" + out[filename]

    return out


def parse_command_line_arguments(name: str) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        prog="Phoebe2"+name,
        description=(
            "Parse Phoebe output into a file "
            "that can be used as input for " + name + "."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input_file", help="Path to the file containing paths to JSON files.")
    # parser.add_argument(
    #     "--symmetrised",
    #     action="store_true",
    #     help="Load the coefficients from a symmetrised calculation output.",
    # )
    parser.add_argument(
        "--isotropic",
        action="store_true",
        help="Reduce all tensors to isotropic form before saving them.",
    )
    parser.add_argument(
        "--momentum",
        action="store_true",
        help="Load momentum contributions to transport coefficients, used for hydrodynamic calculations.",
    )
    parser.add_argument(
        "-d",
        "--dimension",
        default=3,
        help="Number of dimensions for the output"
        "(usually 3, 2 for in-plane components only).",
    )
    parser.add_argument(
        "-o",
        "--outdir",
        default="./phoebe2csv/",
        help="Directory in which the CSV file(s) should be stored",
    )
    args = vars(parser.parse_args())
    file_args = parse_input_file(args["input_file"])
    args.update(file_args)
    return args


def load_json_file(filename: str) -> jsonDict:
    f = open(filename, "r")
    f_dict: jsonDict = json.load(f)
    f.close()
    return f_dict


def bifluid_coefficients(
    no_dim: Dimension, phoebe: dict[str, jsonDict], kind: str
) -> dict[str, Tensor[Any, Dimension]]:
    if kind not in ("electron", "phonon", "cross"):
        raise ValueError("Argument kind has to be one of 'electron', 'phonon', or 'cross'!")

    transport_coefficients: dict[str, Tensor] = {}

    transport_coefficients["temperature"] = Tensor(0, None, "K")
    transport_coefficients["temperature"].load_from_jsonDict(
        phoebe["transport"], "temperatures", "temperatureUnit"
    )

    kappa_name = {"electron": "electronic", "phonon": "phonon", "cross": "crossElPh"}
    # kappa_name = {"electron": "electron", "phonon": "phonon", "cross": "cross"}
    transport_coefficients[kind + "ThermalConductivity"] = Tensor(
        rank=2, dimension=no_dim, unit="W / m / K"
    )
    transport_coefficients[kind + "ThermalConductivity"].load_from_jsonDict(
        phoebe["transport"], kappa_name[kind] + "ThermalConductivity", "thermalConductivityUnit"
    )

    total_sigma = Tensor(2, no_dim, unit="S / m")
    total_sigma.load_from_jsonDict(
        phoebe["transport"], "totalElectricalConductivity", "electricalConductivityUnit"
    )

    if kind != "phonon":
        seebeck_name = {"electron": "selfEl", "cross": "crossElPh"}
        # seebeck_name = {"electron": "electron", "cross": "cross"}
        seebeck = Tensor(2, no_dim, unit="V / K")
        seebeck.load_from_jsonDict(
            phoebe["transport"],
            seebeck_name[kind] + "SeebeckCoefficient",
            "seebeckCoefficientUnit",
            "muV / K",
            1e-6,
        )

        transport_coefficients[kind + "SigmaS"] = Tensor(2, no_dim, unit="A / m / K")
        transport_coefficients[kind + "SigmaS"].components = \
            np.matmul(total_sigma.components, seebeck.components)

    viscosity_name = {"electron": "electron", "phonon": "phonon", "cross": "drag"}
    # viscosity_name = {"electron": "electron", "phonon": "phonon", "cross": "cross"}
    transport_coefficients[kind + "Viscosity"] = Tensor(rank=4, dimension=no_dim, unit="Pa s")
    transport_coefficients[kind + "Viscosity"].load_from_jsonDict(
        phoebe["viscosity"], viscosity_name[kind] + "Viscosity", "viscosityUnit"
    )
    # Phoebe bug (still present): all viscosity tensors are written as viscosity[i, j, l, k] instead of
    # viscosity[i, j, k, l]. Swap the last two indices here, so that the CSV files, and everything that
    # reads them (ballistic corrections, the Mathematica solver), get the tensor in the right order.
    visc = transport_coefficients[kind + "Viscosity"]
    visc.components = np.ascontiguousarray(np.swapaxes(visc.components, 2, 3))

    du_name = {"electron": "electronDu", "phonon": "phononDu", "cross": "crossDuEl"}
    # du_name = {"electron": "electronDu", "phonon": "phononDu", "cross": "crossDu"}
    transport_coefficients[kind + "MomentumDissipationRate"] = Tensor(
        rank=2, dimension=no_dim, unit="s^{-1}"
    )
    transport_coefficients[kind + "MomentumDissipationRate"].load_from_jsonDict(
        phoebe["realSpace"], du_name[kind], "DuUnit", "fs^{-1}", 1e15
    )

    if kind != "cross":
        name = "Ai" if kind == "phonon" else "Gi"
        
        transport_coefficients[kind + "SpecificMomentum"] = Tensor(1, no_dim, unit="kg/m/(mum)^2")
        transport_coefficients[kind + "SpecificMomentum"].load_from_jsonDict(
            phoebe["realSpace"], name, name + "Unit", "pg/(mum)^3", 1e-9
        )

        transport_coefficients[kind + "EnergyVelocityTensor"] = Tensor(2, no_dim, "m/s")
        transport_coefficients[kind + "EnergyVelocityTensor"].load_from_jsonDict(
            phoebe["realSpace"], kind + "Wji0", "wUnit"
        )

    if kind == "electron":
        transport_coefficients[kind + "ElectricalConductivity"] = Tensor(2, no_dim, unit="S / m")
        transport_coefficients[kind + "ElectricalConductivity"].load_from_jsonDict(
            phoebe["transport"], "totalElectricalConductivity", "electricalConductivityUnit"
        )

        transport_coefficients["chargeVelocityTensor"] = Tensor(2, no_dim, "m/s")
        transport_coefficients["chargeVelocityTensor"].load_from_jsonDict(
            phoebe["realSpace"], "Wjie", "wUnit"
        )

    # normalisation constants
    transport_coefficients["U"] = Tensor(0, None, "Coulomb$^2$/(m$^3$*J)")
    transport_coefficients["U"].load_from_jsonDict(
        phoebe["realSpace"], "U", "UUnit", "Coulomb$^2$/(m$^3$*eV)", 1 / eV
    )

    electronSpecificHeat: Scalar = Tensor(0, None, "J / K / m^3")
    electronSpecificHeat.load_from_jsonDict(
        phoebe["realSpace"], "electronSpecificHeat", "specificHeatUnit"
    )

    phononSpecificHeat: Scalar = Tensor(0, None, "J / K / m^3")
    phononSpecificHeat.load_from_jsonDict(
        phoebe["realSpace"], "phononSpecificHeat", "specificHeatUnit"
    )

    transport_coefficients["specificHeat"] = Tensor(0, None, "J / K / m^3")
    transport_coefficients["specificHeat"].components = (
        phononSpecificHeat.components + electronSpecificHeat.components
    )

    return transport_coefficients


def load_momentum_entry(tensor: Tensor, phoebe: dict[str, jsonDict], *args) -> None:
    """
    Load a momentum contribution (momentumSeebeck, momentumElectricalConductivity) into tensor.
    These entries moved between Phoebe versions: newer output has them in the real-space
    coefficients file, older output in the transport coefficients file (there with an extra
    leading numCalc axis, which load_from_jsonDict strips). Try the new location first.
    args are passed on to Tensor.load_from_jsonDict.
    """
    try:
        tensor.load_from_jsonDict(phoebe["realSpace"], *args)
    except KeyError:
        tensor.load_from_jsonDict(phoebe["transport"], *args)


def momentum_contributions(
    no_dim: Dimension, phoebe: dict[str, jsonDict]
) -> dict[str, Tensor[Any, Dimension]]:
    transport_coefficients: dict[str, Tensor] = {}

    electronSpecificHeat: Scalar = Tensor(0, None, "J / K / m^3")
    electronSpecificHeat.load_from_jsonDict(
        phoebe["realSpace"], "electronSpecificHeat", "specificHeatUnit"
    )

    phononSpecificHeat: Scalar = Tensor(0, None, "J / K / m^3")
    phononSpecificHeat.load_from_jsonDict(
        phoebe["realSpace"], "phononSpecificHeat", "specificHeatUnit"
    )

    specHeat = (
        phononSpecificHeat.components + electronSpecificHeat.components
    )
    wjie = Tensor(2, no_dim, unit="K")
    wjie.load_from_jsonDict(phoebe["realSpace"], "Wjie", "temperatureUnit")
    ewji0 = Tensor(2, no_dim, unit="K")
    ewji0.load_from_jsonDict(phoebe["realSpace"], "electronWji0", "temperatureUnit")
    pwji0 = Tensor(2, no_dim, unit="K")
    pwji0.load_from_jsonDict(phoebe["realSpace"], "phononWji0", "temperatureUnit")
    eDu = Tensor(2, no_dim, unit="s^{-1}")
    eDu.load_from_jsonDict(phoebe["realSpace"], "electronDu", "DuUnit", "fs^{-1}", 1e15)
    pDu = Tensor(2, no_dim, unit="s^{-1}")
    pDu.load_from_jsonDict(phoebe["realSpace"], "phononDu", "DuUnit", "fs^{-1}", 1e15)

    transport_coefficients["electronSigmaS"] = Tensor(2, no_dim, unit="A / m / K")
    # transport_coefficients["electronSigmaS"].load_from_jsonDict(
    #     phoebe["realSpace"],
    #     "momentumSigmaS",
    #     "temperatureUnit",  # dirty hack, need Jenny's help
    #     "K",
    #     1e-6,
    # )
    # the momentum entries moved from the transport to the real-space file in newer Phoebe versions
    momSeebeck = Tensor(2, no_dim, unit="V / K")
    load_momentum_entry(
        momSeebeck, phoebe, "momentumSeebeck", "seebeckCoefficientUnit", "muV / K", 1e-6
    )
    momSigma = Tensor(2, no_dim, unit="S / m")
    load_momentum_entry(
        momSigma, phoebe, "momentumElectricalConductivity", "electricalConductivityUnit"
    )
    transport_coefficients["electronSigmaS"].components = \
        momSigma.components @ momSeebeck.components

    transport_coefficients["electronThermalConductivity"] = Tensor(
        rank=2, dimension=no_dim, unit="K"
    )
    transport_coefficients["electronThermalConductivity"].components = \
        specHeat * ewji0.components @ np.linalg.inv(eDu.components) @ ewji0.components

    transport_coefficients["phononThermalConductivity"] = Tensor(
        rank=2, dimension=no_dim, unit="K"
    )
    transport_coefficients["phononThermalConductivity"].components = \
        specHeat * pwji0.components @ np.linalg.inv(pDu.components) @ pwji0.components

    transport_coefficients["electronElectricalConductivity"] = Tensor(
        rank=2, dimension=no_dim, unit="K"
    )
    load_momentum_entry(
        transport_coefficients["electronElectricalConductivity"], phoebe,
        "momentumElectricalConductivity", "temperatureUnit"
    )

    # print("elThCnd: ", transport_coefficients["electronThermalConductivity"].components)
    # print("phThChd: ", transport_coefficients["phononThermalConductivity"].components)

    return transport_coefficients


def save_to_csv(path: str, data: dict[str, Tensor]) -> None:
    with open(path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        for name, t in data.items():
            writer.writerow((
                name, 
                t.unit, 
                Tensor._components_to_str(t.components, fmt="Mathematica")
            ))


def get_specific_ballistic_coeffs(data: dict[str, jsonDict], no_dim: int) -> dict[str, Tensor]:
    assert data["transport"]["temperatureUnit"] == "K"
    assert data["transport"]["chemicalPotentialUnit"] == "eV"
    T, mu = data["transport"]["temperatures"][0], data["transport"]["chemicalPotentials"][0]
    print(f"{T,mu=}")
 
    el_bs = tensor.parse_bandstructure_data(data["electron_bandstructure"])
    ph_bs = tensor.parse_bandstructure_data(data["phonon_bandstructure"])
    spec_ball = \
        ballistic_corrections.calculate_specific_ballistic_contributions(el_bs, T, mu, no_dim) | \
        ballistic_corrections.calculate_specific_ballistic_contributions(ph_bs, T, mu, no_dim)
    
    return spec_ball


def main():
    args = parse_command_line_arguments("Mathematica")
    no_dim = int(args["dimension"])
    # sym_str = "sym-" if args["symmetrised"] else ""

    print("Running with following options:")
    for k, v in args.items():
        print("\t", k, v)

    phoebe_data: dict[str, jsonDict] = {}

    phoebe_data["transport"] = load_json_file(args["transport_coefficients"])
    phoebe_data["viscosity"] = load_json_file(args["viscosity"])
    phoebe_data["realSpace"] = load_json_file(args["real_space_coefficients"])
    phoebe_data["electron_bandstructure"] = load_json_file(args["electron_bandstructure"])
    phoebe_data["phonon_bandstructure"] = load_json_file(args["phonon_bandstructure"])

    filename = "/coupled_transport"
    if args["momentum"]:
        filename += "_mom"

    spec_ball = get_specific_ballistic_coeffs(phoebe_data, no_dim)

    # save_to_csv("coupled_coeffs.csv", coupled_coefficients())
    bulk_coeffs: dict[str, Tensor] = {}
    for kind in "electron", "phonon", "cross":
        bulk_coeffs |= bifluid_coefficients(no_dim, phoebe_data, kind)
    if args["momentum"]:
        momentum_contrib = momentum_contributions(no_dim, phoebe_data)

        # scale ballistic corrections
        for coeff in spec_ball.values():
            if "Conductivity" not in coeff.name and "SigmaS" not in coeff.name:
                continue
            name = coeff.name
            # print("Scaling ballistic contribution: ", name)
            coeff.components *= \
                (bulk_coeffs[name].num - momentum_contrib[name].num) \
                / bulk_coeffs[name].num

        # remove momentum contributions from transport coefficients
        for name in "electronElectricalConductivity", "electronSigmaS", "electronThermalConductivity", "phononThermalConductivity":
            bulk_coeffs[name].components -= momentum_contrib[name].components

    if args["isotropic"]:
        for name, t in bulk_coeffs.items():
            bulk_coeffs[name] = t.get_isotropic_form()

    effective = ballistic_corrections.calculate_effective_transport_coefficients(
        bulk_coeffs, spec_ball, args["sample_size"], args["is_dense"])

    # add coefficients that are not changed by ballistic corrections
    for name in bulk_coeffs.keys():
        if "MomentumDissipationRate" in name \
                or "Tensor" in name \
                or "SpecificMomentum" in name \
                or name in ("U", "specificHeat", "temperature"):
            effective[name] = bulk_coeffs[name]
    
    save_to_csv(args["outdir"] + "/bulk_coefficients.csv", bulk_coeffs)
    save_to_csv(args["outdir"] + "/effective_coefficients.csv", effective)


if __name__ == "__main__":
    main()

