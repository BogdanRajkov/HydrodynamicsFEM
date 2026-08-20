#!/usr/bin/env wolframscript
(* ::Package:: *)

(* ::Title:: *)
(*Steady-state solution of the viscous thermoelectric equations*)

name = "graphitePdopedNoDu";
dims={0.5, 1.25, 6, 0.01};
viscBound=0.005;
bLength = viscBound/5;
{a,b,R,d}=dims;
eLength = R/50;
goal = 10;

{\[Delta]T,\[Delta]V}={!dT,!dV};
{Ue0, Up0}={!Ue0, !Up0};

dir = DirectoryName @ $InputFileName;
libDirectory = "~/HydrodynamicsFEM/";
dataDirectory = "../../parameters/" <> name <> "/";
resultsDirectory = ("~/FEMdata/" <> name <> "/" <>
    "dT-" <> ToString[\[Delta]T] <> "K-dV-" <> ToString[\[Delta]V] <>  "mV-Ue0-" <> ToString[Ue0] <> "-Up0-" <> ToString[Up0] <> "/");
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
ClearAll[T,V,Uex,Uey,Upx,Upy,T0,V0,Uex0,Uey0,Upx0,Upy0,Uel0,Uph0];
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
Print[Parameters];

Print["Import and ballistic corrections done."];

(*Checking DDN parameters*)
ClearAll[MomMatrix];
\[Gamma]=Map[#[[1,1]]&,{{#\[Sigma],#\[Sigma]*#Seebeck},{#\[Alpha],#\[Kappa]}}&@Parameters,{2}];
ElMomMatrix=Map[#[[1,1]]&,{
{-#We^2*#U,#We #W0e*Sqrt[#U #Ctot/#Teq]},
{-#We#W0e*Sqrt[#U #Ctot #Teq],#W0e^2#Ctot}
}&@Parameters,{2}];
PhMomMatrix=Map[#[[1,1]]&,{
{{{0}},{{0}}},
{{{0}},#W0p^2#Ctot}
}&@Parameters,{2}];
Inverse[\[Gamma]]*ElMomMatrix/Parameters["Dues"][[1,1]];
Inverse[\[Gamma]]*PhMomMatrix/Parameters["Dups"][[1,1]];
Print["Electron length:",Sqrt[#\[Eta]es[[1,1,1,1]]/(#Dues[[1,1]]*#G[[1]])]&@Parameters];
Print["Phonon length:",Sqrt[#\[Eta]ps[[1,1,1,1]]/(#Dups[[1,1]]*#A[[1]])]&@Parameters];

(* ::Input::Initialization:: *)
SetOptions[DensityPlot,defaults[dims]];
SetOptions[StreamDensityPlot,defaults[dims]];
SetSlipFactor[dims,0.001,viscBound];


(* ::Input::Initialization:: *)
Print["Solving VTE."];
Print["Since last time: ", TimeObject[Now]-currTime];
currTime =  TimeObject[Now];
Print["Current time:", currTime];
Print[PhononMomentumConservation[T, V, U[Uex, Uey], U[Upx, Upy], SlipFactor]]
bcs = (DirichletBCs[T, V, U[Uex, Uey], U[Upx, Upy], \[Delta]T, \[Delta]V, Ue0, Up0])[Parameters]
solutionVTE = BifluidSolve[{T, V, U[Uex, Uey], U[Upx, Upy]}, bcs, Parameters, mesh, SlipFactor, goal];


(* ::Input::Initialization:: *)
Compact[T_, V_, Uex_, Uey_, Upx_, Upy_]:= {T,V,U[Uex,Uey],U[Upx,Upy]};
{T0,V0,Uel0,Uph0}=Compact@@solutionVTE;
Print["VTE solved."];
Print["Since last time: ", TimeObject[Now]-currTime];
currTime =  TimeObject[Now];
Print["Current time:", currTime];


(* ::Input::Initialization:: *)
QT[x_,y_]=(-#\[Kappa] . Grad[T0[x,y],{x,y}])*10^-6&@Parameters; (*W/(\[Mu]m)^2*)
QV[x_,y_]=(-#\[Alpha] . Grad[V0[x,y],{x,y}])*10^-6&@Parameters; (*W/(\[Mu]m)^2*)
QEl[x_,y_]=(#W0e . Sqrt[#Ctot*#Teq*#G]*Uel0[x,y])*10^-6&@Parameters;
QPh[x_,y_]=(#W0p . Sqrt[#Ctot*#Teq*#A]*Uph0[x,y])*10^-6&@Parameters; (*W/(\[Mu]m)^2*)
QTot[x_,y_]=QT[x,y] + QV[x,y] + QEl[x,y] + QPh[x,y];

JT[x_,y_]=-(#\[Sigma] . Grad[V0[x,y],{x,y}])*10^-6&@Parameters;(*A/(\[Mu]m)^2*) 
JV[x_,y_]=-((#\[Sigma] . #Seebeck) . Grad[T0[x,y],{x,y}])*10^-6&@Parameters;(*A/(\[Mu]m)^2*) 
JEl[x_,y_]=-#We . Sqrt[#U*#G]*Uel0[x,y]*10^-6&@Parameters;(*A/(\[Mu]m)^2*)
JTot[x_,y_]=JT[x,y] + JV[x,y] + JEl[x,y];

Print["Exporting solutions..."];
Print["Since last time: ", TimeObject[Now]-currTime];
currTime =  TimeObject[Now];
Print["Current time:", currTime];
points = T0["Coordinates"][[1]]["Coordinates"];
{x, y} = Transpose[points];
Print["Scalar fields..."];
exportData = Transpose[{x, y, T0["ValuesOnGrid"], solutionVTE[[2]]["ValuesOnGrid"], solutionVTE[[3]]["ValuesOnGrid"], solutionVTE[[4]]["ValuesOnGrid"], solutionVTE[[5]]["ValuesOnGrid"], solutionVTE[[6]]["ValuesOnGrid"]}];
Print["Since last time: ", TimeObject[Now]-currTime];
currTime =  TimeObject[Now];
Print["Current time:", currTime];
Print["Vector fields..."]
Print["Since last time: ", TimeObject[Now]-currTime];
currTime =  TimeObject[Now];
Print["Current time:", currTime];
QData = Flatten /@ ({#, QTot@@#, QT@@#, QV@@#, QEl@@#, QPh@@#}& /@ points);
JData = Flatten /@ ({#, JTot@@#, JT@@#, JV@@#, JEl@@#}& /@ points);
Print["Writing to files..."]
Print["Since last time: ", TimeObject[Now]-currTime];
currTime =  TimeObject[Now];
Print["Current time:", currTime];
Export[resultsDirectory<>"solutions.csv",exportData,"TableHeadings"->{"x", "y", "T", "Veff", "u_ex", "u_ey", "u_px", "u_py"}];
Export[
    resultsDirectory<>"Q.csv", QData,
    "TableHeadings"->{"x", "y", "Qx", "Qy", "QTx", "QTy", "QVx", "QVy", "QElx", "QEly", "QPhx", "QPhy"}
];
Export[resultsDirectory<>"J.csv",JData,"TableHeadings"->{"x", "y", "Jx", "Jy", "JTx", "JTy", "JVx", "JVy", "JElx", "JEly"}];
Print["Done."];
Print["Since last time: ", TimeObject[Now]-currTime];
currTime =  TimeObject[Now];
Print["Current time:", currTime];
