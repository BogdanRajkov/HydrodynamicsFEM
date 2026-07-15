#!/usr/bin/env wolframscript
(* ::Package:: *)

(* ::Title:: *)
(*Steady-state solution of the viscous thermoelectric equations*)

name = "graphitePdoped";
dims={0.5, 1.25, 6, 0.01};
viscBound=0.005;
bLength = viscBound/5;
{a,b,R,d}=dims;
eLength = R/50;
goal = 10;

{\[Delta]T,\[Delta]V,Ubc}={0.1,0,0};

dir = DirectoryName @ $InputFileName;
libDirectory = "~/HydrodynamicsFEM/";
dataDirectory = "../parameters/" <> name <> "/";
resultsDirectory = ("~/FEMdata/" <> name <> "/" <>
    "mixed-dT-" <> ToString[\[Delta]T] <> "K-dV-" <> ToString[\[Delta]V] <>  "mV-U0-" <> ToString[Ubc] <> "/");
Print["Directory: " <> dir];
currTime =  TimeObject[Now];
Print["Current time:", currTime];

\[Delta]V = \[Delta]V / 1000; (*from mV to V*)

(* ::Input::Initialization:: *)
Get[libDirectory<>"geometry_tunnel.wl"];
Get[libDirectory<>"VTE_package.wl"];
Needs["NDSolve`FEM`"];


(* ::Chapter:: *)
(*Main*)


(* ::Input::Initialization:: *)
ClearAll[path,Data,length,width];
ClearAll[T,V,Ux,Uy,T0,V0,U0];
ClearAll[QT,QV,QEl,QPh,QTot,JT,JV,JEl,JTot];


(* ::Input::Initialization:: *)
mesh = emesh[dims, viscBound, bLength, eLength];

Data = Import[dataDirectory <> "effective_coefficients.csv", "Dataset", HeaderLines -> {0, 1}];
Parameters = Composition[AddAlpha, ImportCSV][Data];
AssociateTo[Parameters, "NoMarkers" -> Max[NDSolve`FEM`ElementMarkers[mesh["BoundaryElements"]]]];
Parameters["Seebeck"] = {{1, 0}, {0, 1}}*(#\[Alpha][[1, 1]]/#\[Sigma][[1, 1]]/#Teq) &@ Parameters;
AddSlipViscosity[Parameters, "\[Eta]es"];
AddSlipViscosity[Parameters, "\[Eta]ed"];
AddSlipViscosity[Parameters, "\[Eta]ps"];
AddSlipViscosity[Parameters, "\[Eta]pd"];

Print["Import and ballistic corrections done."];

(* ::Input::Initialization:: *)
SetOptions[DensityPlot,defaults[dims]];
SetOptions[StreamDensityPlot,defaults[dims]];
SetSlipFactor[dims,0.001,viscBound];


(* ::Input::Initialization:: *)
Print["Solving VTE."];
Print["Since last time: ", TimeObject[Now]-currTime];
currTime =  TimeObject[Now];
Print["Current time:", currTime];
bcs = (DirichletBCs[T, V, U[Ux, Uy], \[Delta]T, \[Delta]V, Ubc])[Parameters]

sf[x_, y_] = 1;

Print[Private`EnergyConservation[T, V, U[Ux, Uy]]@Parameters];
Print[Private`ChargeConservation[T, V, U[Ux, Uy]]@Parameters];
Print[Private`MomentumConservation[T, V, U[Ux, Uy], sf]@Parameters];


Print[Private`EnergyConservation[T, V, U[Uex, Uey], U[Upx, Upy]]@Parameters];
Print[Private`ChargeConservation[T, V, U[Uex, Uey], U[Upx, Upy]]@Parameters];
Print[Private`ElectronMomentumConservation[T, V, U[Uex, Uey], U[Upx, Upy], sf]@Parameters];
Print[Private`PhononMomentumConservation[T, V, U[Uex, Uey], U[Upx, Upy], sf]@Parameters];

