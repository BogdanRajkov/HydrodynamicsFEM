#!/usr/bin/python3
# TODO: electron only

import argparse
import csv
import json
from typing import Any, Literal

import numpy as np

import tensor
from tensor import Dimension, Tensor

jsonDict = dict[str, Any]

# Tensor types - should make the code easier to read
Scalar = Tensor[Literal[0], Any]
Vector = Tensor[Literal[1], Any]
Tij = Tensor[Literal[2], Any]
Tijkl = Tensor[Literal[4], Any]


def parse_input_file(path: str) -> dict[str, Any]:
    # Parses the input file from *path*.
    # Returns a dictionary with options
    out: dict[str, Any] = {}
    filenames = [
        "prefix",
        "transport_coefficients",
        "real_space_coefficients",
        "viscosity",
        # "bandstructure",
        "electron_bandstructure",
        "phonon_bandstructure"
    ]
    option_names = [
        "dimension",
        "electron_only",
        "phonon_only",
        # "symmetrised",
        "bifluid",
        "isotropic",
        "outdir"
    ]
    with open(path, "r") as file:
        lines = file.readlines()

    for line in lines:
        line = line.split("#")[0]
        words = line.split()
        if len(words) == 0:
            continue
        elif len(words) == 2:
            name, value = words
        elif len(words) == 3 and words[1] == "=":
            name, _, value = words
        else:
            raise ValueError(f"Parser confused by line {line}.")

        if name not in filenames + option_names:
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
        elif option in ("electron_only", "phonon_only", "isotropic", "bifluid"):
            value = out[option]
            if value in ("True", "true", "T"):
                out[option] = True
            else:
                out[option] = False
        elif option in ("dimension"):
            out[option] = int(out[option])
        else:
            raise RuntimeError(f"Bogdan forgot to parse {option}!")

    if "prefix" not in out.keys():
        return out

    for filename in filenames + ["outdir"]:
        if filename == "prefix":
            continue
        out[filename] = out["prefix"] + "/" + out[filename]

    return out


def parse_command_line_arguments(name: str) -> dict[str, str]:
    parser = argparse.ArgumentParser(
        prog="Phoebe2"+name,
        description=(
            "Parse Phoebe output into a file "
            "that can be used as input for " + name + "."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--phonon-only",
        action="store_true",
        help="Output coefficients corresponding to phonon transport only.",
    )
    parser.add_argument(
        "--electron-only",
        action="store_true",
        help="Output coefficients corresponding to electron transport only.",
    )
    parser.add_argument("input_file", help="Path to the file containing paths to JSON files.")
    parser.add_argument("--bifluid", action="store_true", help="Parse for bifluid calculation.")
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
    no_dim: Dimension, phoebe: dict[str, jsonDict]
) -> dict[str, Tensor[Any, Dimension]]:
    transport_coefficients: dict[str, Tensor] = {}

    transport_coefficients["temperature"] = Tensor(0, None, "K")
    transport_coefficients["temperature"].load_from_jsonDict(
        phoebe["transport"], "temperatures", "temperatureUnit"
    )

    transport_coefficients["seebeckCoefficient"] = Tensor(2, no_dim, unit="V / K")
    transport_coefficients["seebeckCoefficient"].load_from_jsonDict(
        phoebe["transport"],
        "totalSeebeckCoefficient",
        "seebeckCoefficientUnit",
        "muV / K",
        1e-6,
    )

    transport_coefficients["thermalConductivity"] = Tensor(
        rank=2, dimension=no_dim, unit="W / m / K"
    )
    transport_coefficients["thermalConductivity"].load_from_jsonDict(
        phoebe["transport"], "totalThermalConductivity", "thermalConductivityUnit"
    )

    transport_coefficients["electricalConductivity"] = Tensor(2, no_dim, unit="S / m")
    transport_coefficients["electricalConductivity"].load_from_jsonDict(
        phoebe["transport"], "totalElectricalConductivity", "electricalConductivityUnit"
    )

    transport_coefficients["electronViscosity"] = Tensor(rank=4, dimension=no_dim, unit="Pa s")
    transport_coefficients["electronViscosity"].load_from_jsonDict(
        phoebe["viscosity"], "electronViscosity", "viscosityUnit"
    )

    transport_coefficients["phononViscosity"] = Tensor(rank=4, dimension=no_dim, unit="Pa s")
    transport_coefficients["phononViscosity"].load_from_jsonDict(
        phoebe["viscosity"], "phononViscosity", "viscosityUnit"
    )

    transport_coefficients["dragViscosity"] = Tensor(rank=4, dimension=no_dim, unit="Pa s")
    transport_coefficients["dragViscosity"].load_from_jsonDict(
        phoebe["viscosity"], "dragViscosity", "viscosityUnit"
    )

    transport_coefficients["electronMomentumDissipationRate"] = Tensor(
        rank=2, dimension=no_dim, unit="s^{-1}"
    )
    transport_coefficients["electronMomentumDissipationRate"].load_from_jsonDict(
        phoebe["realSpace"], "electronDu", "DuUnit", "fs^{-1}", 1e15
    )

    transport_coefficients["phononMomentumDissipationRate"] = Tensor(
        rank=2, dimension=no_dim, unit="s^{-1}"
    )
    transport_coefficients["phononMomentumDissipationRate"].load_from_jsonDict(
        phoebe["realSpace"], "phononDu", "DuUnit", "fs^{-1}", 1e15
    )

    transport_coefficients["dragMomentumDissipationRate"] = Tensor(
        rank=2, dimension=no_dim, unit="s^{-1}"
    )
    transport_coefficients["dragMomentumDissipationRate"].load_from_jsonDict(
        phoebe["realSpace"], "dragDuEl", "DuUnit", "fs^{-1}", 1e15
    )

    transport_coefficients["phononSpecificMomentum"] = Tensor(1, no_dim, unit="kg/m/(mum)^2")
    transport_coefficients["phononSpecificMomentum"].load_from_jsonDict(
        phoebe["realSpace"], "Ai", "AiUnit", "pg/(mum)^3", 1e-9
    )

    transport_coefficients["electronSpecificMomentum"] = Tensor(1, no_dim, unit="kg/m/(mum)^2")
    transport_coefficients["electronSpecificMomentum"].load_from_jsonDict(
        phoebe["realSpace"], "Gi", "GiUnit", "pg/(mum)^3", 1e-9
    )

    transport_coefficients["chargeVelocityTensor"] = Tensor(2, no_dim, "m/s")
    transport_coefficients["chargeVelocityTensor"].load_from_jsonDict(
        phoebe["realSpace"], "Wjie", "wUnit"
    )

    transport_coefficients["phononEnergyVelocityTensor"] = Tensor(2, no_dim, "m/s")
    transport_coefficients["phononEnergyVelocityTensor"].load_from_jsonDict(
        phoebe["realSpace"], "phononWji0", "wUnit"
    )

    transport_coefficients["electronEnergyVelocityTensor"] = Tensor(2, no_dim, "m/s")
    transport_coefficients["electronEnergyVelocityTensor"].load_from_jsonDict(
        phoebe["realSpace"], "electronWji0", "wUnit"
    )

    transport_coefficients["U"] = Tensor(0, None, "Coulomb$^2$/(m$^3$*J)")
    transport_coefficients["U"].load_from_jsonDict(
        phoebe["realSpace"], "U", "UUnit", "Coulomb$^2$/(m$^3$*eV)", 1 / 1.602176487e-19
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


def coupled_coefficients(
    no_dim: Dimension, phoebe: dict[str, jsonDict]
) -> dict[str, Tensor[Any, Dimension]]:
    transport_coefficients: dict[str, Tensor] = {}

    transport_coefficients["temperature"] = Tensor(0, None, "K")
    transport_coefficients["temperature"].load_from_jsonDict(
        phoebe["transport"], "temperatures", "temperatureUnit"
    )

    transport_coefficients["seebeckCoefficient"] = Tensor(2, no_dim, unit="V / K")
    transport_coefficients["seebeckCoefficient"].load_from_jsonDict(
        phoebe["transport"],
        "totalSeebeckCoefficient",
        "seebeckCoefficientUnit",
        "muV / K",
        1e-6,
    )

    transport_coefficients["thermalConductivity"] = Tensor(
        rank=2, dimension=no_dim, unit="W / m / K"
    )
    transport_coefficients["thermalConductivity"].load_from_jsonDict(
        phoebe["transport"], "totalThermalConductivity", "thermalConductivityUnit"
    )

    transport_coefficients["electricalConductivity"] = Tensor(2, no_dim, unit="S / m")
    transport_coefficients["electricalConductivity"].load_from_jsonDict(
        phoebe["transport"], "totalElectricalConductivity", "electricalConductivityUnit"
    )

    transport_coefficients["viscosity"] = Tensor(rank=4, dimension=no_dim, unit="Pa s")
    transport_coefficients["viscosity"].load_from_jsonDict(
        phoebe["viscosity"], "totalViscosity", "viscosityUnit"
    )

    transport_coefficients["momentumDissipationRate"] = Tensor(
        rank=2, dimension=no_dim, unit="s^{-1}"
    )
    transport_coefficients["momentumDissipationRate"].load_from_jsonDict(
        phoebe["realSpace"], "Du", "DuUnit", "fs^{-1}", 1e15
    )

    phononSpecificMomentum: Vector = Tensor(1, no_dim, unit="kg/m/(mum)^2")
    phononSpecificMomentum.load_from_jsonDict(
        phoebe["realSpace"], "Ai", "AiUnit", "pg/(mum)^3", 1e-9
    )

    electronSpecificMomentum: Vector = Tensor(1, no_dim, unit="kg/m/(mum)^2")
    electronSpecificMomentum.load_from_jsonDict(
        phoebe["realSpace"], "Gi", "GiUnit", "pg/(mum)^3", 1e-9
    )

    transport_coefficients["specificMomentum"] = Tensor(1, no_dim, unit="kg/m/(mum)^2")
    transport_coefficients["specificMomentum"].components = (
        electronSpecificMomentum.components + phononSpecificMomentum.components
    )

    transport_coefficients["chargeVelocityTensor"] = Tensor(2, no_dim, "m/s")
    transport_coefficients["chargeVelocityTensor"].load_from_jsonDict(
        phoebe["realSpace"], "Wjie", "wUnit"
    )

    transport_coefficients["energyVelocityTensor"] = Tensor(2, no_dim, "m/s")
    transport_coefficients["energyVelocityTensor"].load_from_jsonDict(
        phoebe["realSpace"], "Wji0", "wUnit"
    )

    transport_coefficients["U"] = Tensor(0, None, "Coulomb$^2$/(m$^3$*J)")
    transport_coefficients["U"].load_from_jsonDict(
        phoebe["realSpace"], "U", "UUnit", "Coulomb$^2$/(m$^3$*eV)", 1 / 1.602176487e-19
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


def electron_only() -> dict[str, Tensor]:
    raise NotImplementedError


def phonon_only(
    no_dim: Dimension, phoebe: dict[str, jsonDict]
) -> dict[str, Tensor[Any, Dimension]]:
    assert isinstance(no_dim, int)
    transport_coefficients: dict[str, Tensor] = {}

    transport_coefficients["temperature"] = Tensor(0, None, "K")
    transport_coefficients["temperature"].load_from_jsonDict(
        phoebe["transport"], "temperatures", "temperatureUnit"
    )

    transport_coefficients["seebeckCoefficient"] = Tensor(2, no_dim, unit="V / K")
    transport_coefficients["seebeckCoefficient"].load_from_jsonDict(
        phoebe["transport"],
        "totalSeebeckCoefficient",
        "seebeckCoefficientUnit",
        "muV / K",
        1e-6,
    )

    transport_coefficients["thermalConductivity"] = Tensor(
        rank=2, dimension=no_dim, unit="W / m / K"
    )
    transport_coefficients["thermalConductivity"].load_from_jsonDict(
        phoebe["transport"], "phononThermalConductivity", "thermalConductivityUnit"
    )

    transport_coefficients["electricalConductivity"] = Tensor(2, no_dim, unit="S / m")
    transport_coefficients["electricalConductivity"].components = np.zeros(
        (no_dim, no_dim)
    )

    transport_coefficients["viscosity"] = Tensor(rank=4, dimension=no_dim, unit="Pa s")
    transport_coefficients["viscosity"].load_from_jsonDict(
        phoebe["viscosity"], "phononViscosity", "viscosityUnit"
    )

    transport_coefficients["momentumDissipationRate"] = Tensor(
        rank=2, dimension=no_dim, unit="s^{-1}"
    )
    transport_coefficients["momentumDissipationRate"].load_from_jsonDict(
        phoebe["realSpace"], "Du", "DuUnit", "fs^{-1}", 1e15
    )

    transport_coefficients["specificMomentum"] = Tensor(1, no_dim, unit="kg/m/(mum)^2")
    transport_coefficients["specificMomentum"].load_from_jsonDict(
        phoebe["realSpace"], "Ai", "AiUnit", "pg/(mum)^3", 1e-9
    )

    transport_coefficients["chargeVelocityTensor"] = Tensor(2, no_dim, "m/s")
    transport_coefficients["chargeVelocityTensor"].components = np.zeros(
        (no_dim, no_dim)
    )

    transport_coefficients["energyVelocityTensor"] = Tensor(2, no_dim, "m/s")
    transport_coefficients["energyVelocityTensor"].load_from_jsonDict(
        phoebe["realSpace"], "Wji0", "wUnit"
    )

    transport_coefficients["U"] = Tensor(0, None, "Coulomb$^2$/(m$^3$*J)")
    transport_coefficients["U"].components = np.array(0)

    transport_coefficients["specificHeat"] = Tensor(0, None, "J / K / m^3")
    transport_coefficients["specificHeat"].load_from_jsonDict(
        phoebe["realSpace"], "phononSpecificHeat", "specificHeatUnit"
    )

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

    # save_to_csv("coupled_coeffs.csv", coupled_coefficients())
    if args["bifluid"]:
        coupled_coeffs = bifluid_coefficients(no_dim, phoebe_data)
    else:
        coupled_coeffs = coupled_coefficients(no_dim, phoebe_data)
    save_to_csv(args["outdir"] + "/coupled_transport.csv", coupled_coeffs)

    assert phoebe_data["transport"]["temperatureUnit"] == "K"
    assert phoebe_data["transport"]["chemicalPotentialUnit"] == "eV"
    T, mu = phoebe_data["transport"]["temperatures"][0], phoebe_data["transport"]["chemicalPotentials"][0]
    print(f"{T,mu=}")
    el_bs = tensor.parse_bandstructure_data(phoebe_data["electron_bandstructure"])
    ph_bs = tensor.parse_bandstructure_data(phoebe_data["phonon_bandstructure"])
    ballistic = \
        tensor.calculate_specific_ballistic_contributions(el_bs, T, mu, no_dim) | \
        tensor.calculate_specific_ballistic_contributions(ph_bs, T, mu, no_dim)
    save_to_csv(args["outdir"] + "/specific_ballistic_corrections.csv", ballistic)

    if args["isotropic"]:
        for name, t in coupled_coeffs.items():
            coupled_coeffs[name] = t.get_isotropic_form()
        save_to_csv(args["outdir"] + "/coupled_transport_isotropic.csv", coupled_coeffs)

    if args["electron_only"]:
        electron_only()

    if args["phonon_only"]:
        phonon_coeffs = phonon_only(no_dim, phoebe_data)
        save_to_csv(args["outdir"] + "/phonon_only.csv", phonon_coeffs)
        if args["isotropic"]:
            for name, t in phonon_coeffs.items():
                phonon_coeffs[name] = t.get_isotropic_form()
            save_to_csv(args["outdir"] + "/phonon_only_isotropic.csv", phonon_coeffs)


if __name__ == "__main__":
    main()

