#!/usr/bin/env wolframscript
(* ::Package:: *)

(* ::Title:: *)
(*Steady-state solution of the viscous thermoelectric equations*)

(* Usage: math -script diffusive.wls <run_dir> <results_dir> <dT> <dV> [geometry [slip_factor]]
   run_dir      run directory; coefficients are read from <run_dir>/parameters/
   results_dir  where solutions.csv, Q.csv and J.csv are written (created if missing)
   dT [K], dV [mV]  thermal and voltage boundary conditions
   geometry     tunnel (default), star or bottle; selects geometry_<geometry>.wl and its dimensions
   slip_factor  factor on the slip viscosity within viscBound of the walls (default 0.001;
                1 means no slip layer, i.e. the full viscosity up to the no-slip walls)
   Relative paths are resolved against the current working directory. *)
scriptArguments = Drop[$CommandLine, First[First @ Position[$CommandLine, "-script"]] + 1];
parseNumber[s_String] := If[StringMatchQ[s, NumberString], ToExpression[s], $Failed];
If[! MemberQ[{4, 5, 6}, Length[scriptArguments]] || ! AllTrue[parseNumber /@ scriptArguments[[3 ;; 4]], NumberQ],
    Print["usage: math -script diffusive.wls <run_dir> <results_dir> <dT> <dV> [geometry [slip_factor]]"];
    Exit[1]];
{runDirectory, resultsDirectory} = StringReplace[ExpandFileName[#] <> "/", "//" -> "/"] & /@ scriptArguments[[1 ;; 2]];
{\[Delta]T,\[Delta]V}=parseNumber /@ scriptArguments[[3 ;; 4]];
name = FileNameTake[runDirectory, -1];
libDirectory = DirectoryName @ AbsoluteFileName @ $InputFileName;
dataDirectory = runDirectory <> "parameters/";
geometry = If[Length[scriptArguments] >= 5, scriptArguments[[5]], "tunnel"];
slipFactor = If[Length[scriptArguments] == 6, parseNumber[scriptArguments[[6]]], 0.001];
If[! NumberQ[slipFactor], Print["slip_factor must be a number"]; Exit[1]];

viscBound=0.1;
bLength = viscBound/5;
Switch[geometry,
    "tunnel", dims = {0.5, 1.25, 6, 0.01}; {a,b,R,d} = dims; eLength = R/30,
    (* Fig. 7 of the paper: {{l, w}, {l1, w1, alpha}, {l2, w2, beta}}, see geometry_star.wl *)
    "star", dims = {{3, 2}, {5, 1, Pi/10}, {5, 1, Pi/10}}; eLength = 0.1,
    (* {length, width}: the rounded inner corners are at (l/5, w/3) and (l/5, 2w/3), i.e. (3, 3) and
       (3, 6) um, as described in geometry_bottle.wl. Its emesh sets its own cell size (l/40) and has no
       refined wall layer, and its SetSlipFactor sets SlipFactor = 1 everywhere (no slip layer). *)
    "bottle", dims = {15, 9}; eLength = dims[[1]]/40,
    _, Print["unknown geometry: " <> geometry]; Exit[1]];
goal = 10;

Print["Run directory: " <> runDirectory];
Print["Geometry: " <> geometry <> ", slip factor: ", slipFactor];
Print["Results directory: " <> resultsDirectory];
Print["dT = ", \[Delta]T, " K, dV = ", \[Delta]V, " mV"];
currTime =  TimeObject[Now];
Print["Current time:", currTime];

\[Delta]V = \[Delta]V / 1000;

(* ::Input::Initialization:: *)
Get[libDirectory<>"geometry_"<>geometry<>".wl"];
(* the star geometry's boundary conditions also take the dimensions *)
geomBCs = If[geometry == "star", DirichletBCs[dims, ##] &, DirichletBCs];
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
(* the bottle geometry's emesh takes only (length, width) *)
mesh = If[geometry == "bottle", emesh @@ dims, emesh[dims, viscBound, bLength, eLength]];
AssociateTo[DiffParameters, "NoMarkers" -> Max[NDSolve`FEM`ElementMarkers[mesh["BoundaryElements"]]]];
DiffParameters["Seebeck"] = {{1, 0}, {0, 1}}*(#\[Alpha][[1, 1]]/#\[Sigma][[1, 1]]/#Teq) &@ DiffParameters;

Print["Import and ballistic corrections done."];

(* ::Input::Initialization:: *)
SetOptions[DensityPlot,defaults[dims]];
SetOptions[StreamDensityPlot,defaults[dims]];
SetSlipFactor[dims,slipFactor,viscBound];

(* ::Input::Initialization:: *)
Print["Solving VTE."];
Print["Since last time: ", TimeObject[Now]-currTime];
currTime =  TimeObject[Now];
Print["Current time:", currTime];
diffBcs = (geomBCs[T, V, \[Delta]T, \[Delta]V])[DiffParameters]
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
