#!/usr/bin/env wolframscript
(* ::Package:: *)

(* ::Title:: *)
(*Steady-state solution of the viscous thermoelectric equations*)

dir = DirectoryName @ $InputFileName;
dir = dir

(* ::Input::Initialization:: *)
Get[dir<>"../../geometry_tunnel.wl"];
Get[dir<>"../../VTE_package.wl"];

(* ::Chapter:: *)
(*Main*)


(* ::Input::Initialization:: *)
ClearAll[path,DataDirectory,Data,length,width];
ClearAll[T,V,Uex,Uey,Upx,Upy,T0,V0,Uex0,Uey0,Upx0,Upy0,Uel0,Uph0,T0Diff,V0Diff,TVHE,UphVHE,UpxVHE,UpyVHE];
ClearAll[Qdelta,QEl,QPh,QTot,Jdelta,JD,JTot];

(* ::Input::Initialization:: *)
DataDirectory = dir<>"../../";
Data=Import[DataDirectory<>"/coupled_transport_isotropic.csv", "Dataset", HeaderLines->{0,1}];
Parameters=Composition[AddAlpha,ImportCSV][Data];
dims={0.5, 1.25, !R, 0.01}*!factor;
{a,b,R,d}=dims;
AssociateTo[Parameters,"NoMarkers"->Max[NDSolve`FEM`ElementMarkers[emesh[dims]["BoundaryElements"]]]]
Print["Import done."]


(* ::Input::Initialization:: *)
{\[Delta]T,\[Delta]V,suffix}={!dT,!dV,!suffix};

(* ::Input::Initialization:: *)
SetOptions[DensityPlot,defaults[dims]];
SetOptions[StreamDensityPlot,defaults[dims]];
SetSlipFactor[dims,0.001,0.1];
GetBifluidSolve[Parameters,emesh[dims],DirichletBCs,SlipFactor];
GetVHESolve[Parameters,emesh[dims],DirichletBCs,SlipFactor];

Print["Solving VTE."]
(* ::Input::Initialization:: *)
solutionVTE=BifluidSolve[{T,V,U[Uex,Uey],U[Upx,Upy]}, \[Delta]T,\[Delta]V];
solutionDiffusive=BifluidSolve[{T,V},\[Delta]T,\[Delta]V];

(* ::Input::Initialization:: *)
Compact[T_, V_, Uex_, Uey_, Upx_, Upy_]:= {T,V,U[Uex,Uey],U[Upx,Upy]};
{T0,V0,Uel0,Uph0}=Compact@@solutionVTE;
{T0Diff, V0Diff}=solutionDiffusive;
Print["VTE solved."]

(* ::Input::Initialization:: *)
QT[x_,y_]=(-#\[Kappa] . Grad[T0[x,y],{x,y}])*10^-6&@Parameters; (*W/(\[Mu]m)^2*)
QV[x_,y_]=(-#\[Alpha] . Grad[V0[x,y],{x,y}])*10^-6&@Parameters; (*W/(\[Mu]m)^2*)
QEl[x_,y_]=(#W0e . Sqrt[#Ctot*#Teq*#G]*Uel0[x,y])*10^-6&@Parameters;
QPh[x_,y_]=(#W0p . Sqrt[#Ctot*#Teq*#A]*Uph0[x,y])*10^-6&@Parameters; (*W/(\[Mu]m)^2*)
QTot[x_,y_]=QT[x,y] + QV[x,y] + QEl[x,y] + QPh[x,y];

QTDiff[x_,y_]=(-#\[Kappa] . Grad[T0Diff[x,y],{x,y}])*10^-6&@Parameters; 
QVDiff[x_,y_]=(-#\[Alpha] . Grad[V0Diff[x,y],{x,y}])*10^-6&@Parameters; 
QDiff[x_,y_]=QTDiff[x,y] + QVDiff[x,y];

JT[x_,y_]=-(#\[Sigma] . Grad[V0[x,y],{x,y}])*10^-6&@Parameters;(*A/(\[Mu]m)^2*) 
JV[x_,y_]=-((#\[Sigma].#Seebeck) . Grad[T0[x,y],{x,y}])*10^-6&@Parameters;(*A/(\[Mu]m)^2*) 
JEl[x_,y_]=-#We . Sqrt[#U*#G]*Uel0[x,y]*10^-6&@Parameters;(*A/(\[Mu]m)^2*)
JTot[x_,y_]=JT[x,y] + JV[x,y] + JEl[x,y];

JTDiff[x_,y_]=-(#\[Sigma] . Grad[V0Diff[x,y],{x,y}])*10^-6&@Parameters;(*A/(\[Mu]m)^2*) 
JVDiff[x_,y_]=-((#\[Sigma].#Seebeck) . Grad[T0Diff[x,y],{x,y}])*10^-6&@Parameters;(*A/(\[Mu]m)^2*) 
JDiff[x_,y_]=JTDiff[x,y] + JVDiff[x,y];

Print["Exporting solutions..."];
points = T0["Coordinates"][[1]]["Coordinates"];
prefix = "/scratch/br414/HydrodynamicsFEM/pdcoo2/a-"<>ToString[a]<>"-b-"<>ToString[b]<>"-R-"<>ToString[R]<>suffix<>"/";
exportData = {#[[1]], #[[2]], T0@@#, V0@@#, (Uel0@@#)[[1]], (Uel0@@#)[[2]], (Uph0@@#)[[1]], (Uph0@@#)[[2]]}& /@ points;
QData = Flatten /@ ({#, QT@@#, QV@@#, QEl@@#, QPh@@#, QTot@@#, QTDiff@@#, QVDiff@@#, QDiff@@#}& /@ points);
JData = Flatten /@ ({#, JT@@#, JV@@#, JEl@@#, JTot@@#, JTDiff@@#, JVDiff@@#, JDiff@@#}& /@ points);
Export[prefix<>"solutions.csv",exportData,"TableHeadings"->{"x", "y", "T", "Veff", "u_ex", "u_ey", "u_px", "u_py"}];
Export[prefix<>"Q.csv",QData,"TableHeadings"->{"x", "y", "QT", "QV", "QEl", "QPh", "QTot", "QTDiff", "QVDiff", "QDiff"}];
Export[prefix<>"J.csv",JData,"TableHeadings"->{"x", "y", "JT", "JV", "JEl", "JTot", "JTDiff", "JVDiff", "JDiff"}];
Print["Done."];
