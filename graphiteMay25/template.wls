#!/usr/bin/env wolframscript
(* ::Package:: *)

(* ::Title:: *)
(*Steady-state solution of the viscous thermoelectric equations*)

name = "graphiteMay25";
dims={0.5, 1.25, 6, 0.01};
viscBound=0.01;
bLength = viscBound/5;
{a,b,R,d}=dims;
eLength = R/5;

{\[Delta]T,\[Delta]V,suffix}={!dT,!dV,!suffix};

dir = DirectoryName @ $InputFileName;
libDirectory = "~/MomentumContributionFEM/";
dataDirectory = "../../parameters/" <> name <> "/";
resultsDirectory = ("/scratch/br414/MomContribFEM/" <> name <> "/" <>
    "dT-" <> ToString[\[Delta]T] <> "K-dV-" <> ToString[\[Delta]V] <>  "mV/");
Print["Directory: " <> dir];

\[Delta]V = \[Delta]V / 1000;

(* ::Input::Initialization:: *)
Get[libDirectory<>"geometry_tunnel_new.wl"];
Get[libDirectory<>"VTE_package_new.wl"];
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
AssociateTo[DiffParameters, "NoMarkers" -> Max[NDSolve`FEM`ElementMarkers[emesh[dims, bLength, eLength]["BoundaryElements"]]]];
DiffParameters["Seebeck"] = {{1, 0}, {0, 1}}*(#\[Alpha][[1, 1]]/#\[Sigma][[1, 1]]/#Teq) &@ DiffParameters;

Data = Import[dataDirectory <> "effective_coefficients.csv", "Dataset", HeaderLines -> {0, 1}];
Parameters = Composition[AddAlpha, ImportCSV][Data];
AssociateTo[Parameters, "NoMarkers" -> Max[NDSolve`FEM`ElementMarkers[emesh[dims, bLength, eLength]["BoundaryElements"]]]];
Parameters["Seebeck"] = {{1, 0}, {0, 1}}*(#\[Alpha][[1, 1]]/#\[Sigma][[1, 1]]/#Teq) &@ Parameters;
AddSlipViscosity[Parameters, "\[Eta]es"];
AddSlipViscosity[Parameters, "\[Eta]ed"];
AddSlipViscosity[Parameters, "\[Eta]ps"];
AddSlipViscosity[Parameters, "\[Eta]pd"];
Print[Parameters];

Print["Import and ballistic corrections done."];

Export[dir<>"mesh.png", emesh[dims, bLength, eLength]["Wireframe"]];
(*Export[dir<>"boundary.png", emesh[dims, bLength, eLength]["Wireframe"["MeshElement"->"BoundaryElements","MeshElementMarkerStyle"->Black,"MeshElementStyle"->{Red,Blue,Green,Yellow}]]];*)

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
Print[PhononMomentumConservation[T, V, U[Uex, Uey], U[Upx, Upy], SlipFactor]]
bcs = (DirichletBCs[T, V, U[Uex, Uey], U[Upx, Upy], \[Delta]T, \[Delta]V])[Parameters]
diffBcs = (DirichletBCs[T, V, \[Delta]T, \[Delta]V])[DiffParameters]
solutionVTE = BifluidSolve[{T, V, U[Uex, Uey], U[Upx, Upy]}, bcs, Parameters, emesh[dims, bLength, eLength], SlipFactor];
solutionDiffusive = BifluidSolve[{T, V}, diffBcs, DiffParameters, emesh[dims, bLength, eLength], SlipFactor];


(* ::Input::Initialization:: *)
Compact[T_, V_, Uex_, Uey_, Upx_, Upy_]:= {T,V,U[Uex,Uey],U[Upx,Upy]};
{T0,V0,Uel0,Uph0}=Compact@@solutionVTE;
{T0Diff, V0Diff}=solutionDiffusive;
Print["VTE solved."];



(* ::Input::Initialization:: *)
QT[x_,y_]=(-#\[Kappa] . Grad[T0[x,y],{x,y}])*10^-6&@Parameters; (*W/(\[Mu]m)^2*)
QV[x_,y_]=(-#\[Alpha] . Grad[V0[x,y],{x,y}])*10^-6&@Parameters; (*W/(\[Mu]m)^2*)
QEl[x_,y_]=(#W0e . Sqrt[#Ctot*#Teq*#G]*Uel0[x,y])*10^-6&@Parameters;
QPh[x_,y_]=(#W0p . Sqrt[#Ctot*#Teq*#A]*Uph0[x,y])*10^-6&@Parameters; (*W/(\[Mu]m)^2*)
QTot[x_,y_]=QT[x,y] + QV[x,y] + QEl[x,y] + QPh[x,y];

QTDiff[x_,y_]=(-#\[Kappa] . Grad[T0Diff[x,y],{x,y}])*10^-6&@ DiffParameters; 
QVDiff[x_,y_]=(-#\[Alpha] . Grad[V0Diff[x,y],{x,y}])*10^-6&@ DiffParameters; 
QDiff[x_,y_]=QTDiff[x,y] + QVDiff[x,y];

JT[x_,y_]=-(#\[Sigma] . Grad[V0[x,y],{x,y}])*10^-6&@Parameters;(*A/(\[Mu]m)^2*) 
JV[x_,y_]=-((#\[Sigma] . #Seebeck) . Grad[T0[x,y],{x,y}])*10^-6&@Parameters;(*A/(\[Mu]m)^2*) 
JEl[x_,y_]=-#We . Sqrt[#U*#G]*Uel0[x,y]*10^-6&@Parameters;(*A/(\[Mu]m)^2*)
JTot[x_,y_]=JT[x,y] + JV[x,y] + JEl[x,y];

JTDiff[x_,y_]=-(#\[Sigma] . Grad[V0Diff[x,y],{x,y}])*10^-6&@ DiffParameters;(*A/(\[Mu]m)^2*) 
JVDiff[x_,y_]=-((#\[Sigma] . #Seebeck) . Grad[T0Diff[x,y],{x,y}])*10^-6&@ DiffParameters;(*A/(\[Mu]m)^2*) 
JDiff[x_,y_]=JTDiff[x,y] + JVDiff[x,y];

Print["Exporting solutions..."];
points = T0["Coordinates"][[1]]["Coordinates"];
(*Export[dir<>"solmesh.png", T0["ElementMesh"]["Wireframe"]];*)
exportData = {#[[1]], #[[2]], T0@@#, V0@@#, (Uel0@@#)[[1]], (Uel0@@#)[[2]], (Uph0@@#)[[1]], (Uph0@@#)[[2]]}& /@ points;
QData = Flatten /@ ({#, QT@@#, QV@@#, QEl@@#, QPh@@#, QTot@@#, QTDiff@@#, QVDiff@@#, QDiff@@#}& /@ points);
JData = Flatten /@ ({#, JT@@#, JV@@#, JEl@@#, JTot@@#, JTDiff@@#, JVDiff@@#, JDiff@@#}& /@ points);
Export[resultsDirectory<>"solutions.csv",exportData,"TableHeadings"->{"x", "y", "T", "Veff", "u_ex", "u_ey", "u_px", "u_py"}];
Export[resultsDirectory<>"Q.csv",QData,"TableHeadings"->{"x", "y", "QT", "QV", "QEl", "QPh", "QTot", "QTDiff", "QVDiff", "QDiff"}];
Export[resultsDirectory<>"J.csv",JData,"TableHeadings"->{"x", "y", "JT", "JV", "JEl", "JTot", "JTDiff", "JVDiff", "JDiff"}];
Print["Done."];
