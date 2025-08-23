#!/usr/bin/env wolframscript
(* ::Package:: *)

(* ::Title:: *)
(*Steady-state solution of the viscous thermoelectric equations*)

name = "graphite_undoped";
dims={0.5, 1.25, 6, 0.01};
viscBound=0.01;
bLength = viscBound/10;
{a,b,R,d}=dims;
eLength = R/30;
goal = 10;

{\[Delta]T,\[Delta]V,suffix}={!dT,!dV,!suffix};

dir = DirectoryName @ $InputFileName;
libDirectory = "~/HydrodynamicsFEM/";
dataDirectory = "../../parameters/" <> name <> "/";
resultsDirectory = ("~/FEMdata/" <> name <> "Diffusive/" <>
    "dT-" <> ToString[\[Delta]T] <> "K-dV-" <> ToString[\[Delta]V] <>  "mV/");
Print["Directory: " <> dir];
currTime =  TimeObject[Now];
Print["Current time:", currTime];

\[Delta]V = \[Delta]V / 1000;

(* ::Input::Initialization:: *)
Get[libDirectory<>"geometry_tunnel.wl"];
Get[libDirectory<>"VTE_package.wl"];
Needs["NDSolve`FEM`"];


(* ::Chapter:: *)
(*Main*)


(* ::Input::Initialization:: *)
ClearAll[path,Data,length,width];
ClearAll[T,V,Uex,Uey,Upx,Upy,T0,V0,Uex0,Uey0,Upx0,Upy0,Uel0,Uph0,T0Diff,V0Diff,TVHE,UphVHE,UpxVHE,UpyVHE];
ClearAll[Qdelta,QEl,QPh,QTot,Jdelta,JD,JTot];


(* ::Input::Initialization:: *)
DiffData = Import[dataDirectory <> "effective_coefficients.csv", "Dataset", HeaderLines -> {0, 1}];
DiffParameters = Composition[AddAlpha, ImportCSV][DiffData];
mesh = emesh[dims, viscBound, bLength, eLength];
AssociateTo[DiffParameters, "NoMarkers" -> Max[NDSolve`FEM`ElementMarkers[mesh["BoundaryElements"]]]];
DiffParameters["Seebeck"] = {{1, 0}, {0, 1}}*(#\[Alpha][[1, 1]]/#\[Sigma][[1, 1]]/#Teq) &@ DiffParameters;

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
diffBcs = (DirichletBCs[T, V, \[Delta]T, \[Delta]V])[DiffParameters]
solutionDiffusive = BifluidSolve[{T, V}, diffBcs, DiffParameters, mesh, SlipFactor, goal];

(* ::Input::Initialization:: *)
{T0Diff, V0Diff}=solutionDiffusive;
Print["VTE solved."];
Print["Since last time: ", TimeObject[Now]-currTime];
currTime =  TimeObject[Now];
Print["Current time:", currTime];

(* ::Input::Initialization:: *)
QTDiff[x_,y_]=(-#\[Kappa] . Grad[T0Diff[x,y],{x,y}])*10^-6&@ DiffParameters; 
QVDiff[x_,y_]=(-#\[Alpha] . Grad[V0Diff[x,y],{x,y}])*10^-6&@ DiffParameters; 
QDiff[x_,y_]=QTDiff[x,y] + QVDiff[x,y];

JTDiff[x_,y_]=-(#\[Sigma] . Grad[V0Diff[x,y],{x,y}])*10^-6&@ DiffParameters;(*A/(\[Mu]m)^2*) 
JVDiff[x_,y_]=-((#\[Sigma] . #Seebeck) . Grad[T0Diff[x,y],{x,y}])*10^-6&@ DiffParameters;(*A/(\[Mu]m)^2*) 
JDiff[x_,y_]=JTDiff[x,y] + JVDiff[x,y];

Print["Exporting solutions..."];
Print["Since last time: ", TimeObject[Now]-currTime];
currTime =  TimeObject[Now];
Print["Current time:", currTime];
points = T0Diff["Coordinates"][[1]]["Coordinates"];
{x, y} = Transpose[points];
Print["Scalar fields..."];
exportData = Transpose[{x, y, T0Diff["ValuesOnGrid"], V0Diff["ValuesOnGrid"]}];
Print["Since last time: ", TimeObject[Now]-currTime];
currTime =  TimeObject[Now];
Print["Current time:", currTime];
Print["Vector fields..."]
Print["Since last time: ", TimeObject[Now]-currTime];
currTime =  TimeObject[Now];
Print["Current time:", currTime];
QData = Flatten /@ ({#, QDiff@@#}& /@ points);
JData = Flatten /@ ({#, JDiff@@#}& /@ points);
(*QData = Flatten /@ ({#, QDiff@@#, QTDiff@@#, QVDiff@@#}& /@ points);
JData = Flatten /@ ({#, JDiff@@#, JTDiff@@#, JVDiff@@#}& /@ points);*)
Print["Writing to files..."]
Print["Since last time: ", TimeObject[Now]-currTime];
currTime =  TimeObject[Now];
Print["Current time:", currTime];
Export[resultsDirectory<>"solutions.csv",exportData,"TableHeadings"->{"x", "y", "TDiff", "VDiff"}];
Export[resultsDirectory<>"Q.csv",QData,"TableHeadings"->{"x", "y", "QDiffx", "QDiffy"}];
Export[resultsDirectory<>"J.csv",JData,"TableHeadings"->{"x", "y", "JDiffx", "JDiffy"}];
(*Export[resultsDirectory<>"Q.csv",QData,"TableHeadings"->{"x", "y", "QDiffx", "QDiffy", "QTDiffx", "QTDiffy", "QVDiffx", "QVDiffy"}];
Export[resultsDirectory<>"J.csv",JData,"TableHeadings"->{"x", "y", "JDiffx", "JDiffy", "JTDiffx", "JTDiffy", "JVDiffx", "JVDiffy"}];*)
Print["Done."];
Print["Since last time: ", TimeObject[Now]-currTime];
currTime =  TimeObject[Now];
Print["Current time:", currTime];
