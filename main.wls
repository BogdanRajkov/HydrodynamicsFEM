#!/usr/bin/env wolframscript
(* ::Package:: *)

(* ::Title:: *)
(*Steady-state solution of the viscous thermoelectric equations*)

dir = DirectoryName @ $InputFileName;
Print["Directory: " <> dir]

(* ::Input::Initialization:: *)
Get[dir<>"geometry_tunnel.wl"];
Get[dir<>"VTE_package.wl"];
(*PacletInstall[dir<>"hessian.paclet"]
Print[Hessian[x*Cos[y],{x,y}]]*)


(* ::Chapter:: *)
(*Main*)


(* ::Input::Initialization:: *)
ClearAll[path,DataDirectory,Data,length,width];
ClearAll[T,V,Uex,Uey,Upx,Upy,T0,V0,Uex0,Uey0,Upx0,Upy0,Uel0,Uph0,T0Diff,V0Diff,TVHE,UphVHE,UpxVHE,UpyVHE];
ClearAll[Qdelta,QEl,QPh,QTot,Jdelta,JD,JTot];
ClearAll[PlotAlong,PlotAcross,ExportPlot];


(* ::Input::Initialization:: *)
(*doping="ntype/1e20";
path="../../graphite/CoupledTransportData/"<>doping<>"/70K/";*)
DataDirectory = dir;
Data=Import[DataDirectory<>"/coupled_transport_isotropic.csv", "Dataset", HeaderLines->{0,1}];
Parameters=Composition[AddAlpha,ImportCSV][Data];
(*dims = {2,1.2};
{length, width} = dims;*)
dims={1,1,1};
AssociateTo[Parameters,"NoMarkers"->Max[NDSolve`FEM`ElementMarkers[emesh[dims]["BoundaryElements"]]]]
(*{length,width}={10,6}*0.2;*)
Print["Import done."]


(* ::Input::Initialization:: *)
(*{\[Delta]T,\[Delta]V,suffix}={0.,.5*10^-3, "_voltage"};*)
{\[Delta]T,\[Delta]V,suffix}={10.,0.,"_temp"};
(*{\[Delta]T,\[Delta]V,suffix}={10.,.5*10^-3,"_combined"};*)


(* ::Input::Initialization:: *)
(*Checking DDN parameters*)
ClearAll[MomMatrix];
\[Gamma]=Map[#[[1,1]]&,{{#\[Sigma],#\[Sigma]*#Seebeck},{#\[Alpha],#\[Kappa]}}&@Parameters,{2}];
ElMomMatrix=Map[#[[1,1]]&,{
{-#We^2*#U,#We#W0e*Sqrt[#U#Ctot/#Teq]},
{-#We#W0e*Sqrt[#U#Ctot#Teq],#W0e^2#Ctot}
}&@Parameters,{2}];
PhMomMatrix=Map[#[[1,1]]&,{
{{{0}},{{0}}},
{{{0}},#W0p^2#Ctot}
}&@Parameters,{2}];
Inverse[\[Gamma]]*ElMomMatrix/Parameters["Dues"][[1,1]]
Inverse[\[Gamma]]*PhMomMatrix/Parameters["Dups"][[1,1]]
Print["Electron length:",Sqrt[#\[Eta]es[[1,1,1,1]]/(#Dues[[1,1]]*#G[[1]])]&@Parameters]
Print["Phonon length:",Sqrt[#\[Eta]ps[[1,1,1,1]]/(#Dups[[1,1]]*#A[[1]])]&@Parameters]


(* ::Input::Initialization:: *)
DimsToString[{length_,width_}]:="l"<>ToString[length]<>"_w"<>ToString[width]<>"_";
DimsToString[{a_,b_,R_}]:="a"<>ToString[a]<>"_b"<>ToString[b]<>"_R"<>ToString[R]<>"_";
GetPrefix[]:="ntype/"<>DimsToString[dims]<>"doping1e20_";


(* ::Input::Initialization:: *)
SetOptions[DensityPlot,defaults[dims]];
SetOptions[StreamDensityPlot,defaults[dims]];
SetSlipFactor[dims,0.001,0.1];
(*SetPlotFunctions[length,width];*)
GetBifluidSolve[Parameters,emesh[dims],DirichletBCs,SlipFactor];
GetVHESolve[Parameters,emesh[dims],DirichletBCs,SlipFactor];


(* ::Input::Initialization:: *)
bcString="\[Delta]T: "<>ToString[\[Delta]T]<>", \[Delta]V: "<>ToString[ScientificForm[\[Delta]V,NumberFormat->((#1<>"E"<>#3)&)]];

(*Print[BifluidVTE`Private`EnergyConservation[T,V,U[ex,ey],U[px,py]][Parameters]]
Print[BifluidVTE`Private`ChargeConservation[T,V,U[ex,ey],U[px,py]][Parameters]]
Print[BifluidVTE`Private`ElectronMomentumConservation[T,V,U[ex,ey],U[px,py],SlipFactor][Parameters]]
Print[BifluidVTE`Private`PhononMomentumConservation[T,V,U[ex,ey],U[px,py],SlipFactor][Parameters]]*)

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
 Qdelta[x_,y_]=(-#\[Kappa] . Grad[T0[x,y],{x,y}]-#\[Alpha] . Grad[V0[x,y],{x,y}])*10^-6&@Parameters; (*W/(\[Mu]m)^2*)
QEl[x_,y_]=(#W0e . Sqrt[#Ctot*#Teq*#G]*Uel0[x,y])*10^-6&@Parameters;
QPh[x_,y_]=(#W0p . Sqrt[#Ctot*#Teq*#A]*Uph0[x,y])*10^-6&@Parameters; (*W/(\[Mu]m)^2*)
QTot[x_,y_]=(Qdelta[x,y]+QEl[x,y]+QPh[x,y]);
QDiff[x_,y_]=(-#\[Kappa] . Grad[T0Diff[x,y],{x,y}]-#\[Alpha] . Grad[V0Diff[x,y],{x,y}])*10^-6&@Parameters; 
Jdelta[x_,y_]=-(#\[Sigma] . Grad[V0[x,y],{x,y}] +
(#\[Sigma].#Seebeck) . Grad[T0[x,y],{x,y}])*10^-6&@Parameters;(*A/(\[Mu]m)^2*) 
JD[x_,y_]=-#We . Sqrt[#U*#G]*Uel0[x,y]*10^-6&@Parameters;(*A/(\[Mu]m)^2*)
JTot[x_,y_]=Jdelta[x,y]+JD[x,y];
JDiff[x_,y_]=-(#\[Sigma] . Grad[V0Diff[x,y],{x,y}] +
(#\[Sigma].#Seebeck) . Grad[T0Diff[x,y],{x,y}])*10^-6&@Parameters;(*A/(\[Mu]m)^2*) 
QT[x_,y_]=-#\[Kappa] . Grad[T0[x,y],{x,y}]*10^-6&@Parameters;

(*temperature=Plot[{T0Diff[x,width/2],T0[x,width/2]},{x,0,length},
"PlotLabel"->"Temperature\n"<>bcString,
PlotStyle->{Red,Green},
PlotLegends->{"Diffusive","VTE"}];
effPotential=Plot[{V0Diff[x,width/2],V0[x,width/2]},{x,0,length},
"PlotLabel"->"Effective Potential\n"<>bcString,
PlotStyle->{Red,Green},
PlotLegends->{"Diffusive","VTE"}];
elVel=PlotAlong[{Uel0[#1,#2][[1]]}&,"PlotLabel"->"Electron Velocity \n"<>bcString];
phVel=PlotAlong[{Uph0[#1,#2][[1]]}&,"PlotLabel"->"Phonon Velocity \n"<>bcString];
Grid[{{temperature,effPotential},{elVel,phVel}}]*)

(*Print["Calculating stats."];
MaxAlong[f_]:=Max[Table[f[x,width/2],{x,0,length,length/500}]];
MaxDeviation[f_,g_] := Max[Table[Abs[f[x,width/2]-g[x,width/2]],{x,0,length,length/500}]];
Print[MaxAlong[Uel0[#1,#2][[1]]&]];
Print[MaxAlong[Uph0[#1,#2][[1]]&]];
Print["Exporting."];
Export[dir<>"results.csv",{
{"maxTemperatureDeviation", MaxDeviation[T0,T0Diff]},
{"maxPotentialDeviation", MaxDeviation[V0,V0Diff]},
{"maxElectronVelocity",MaxAlong[Uel0[#1,#2][[1]]&]},
{"maxPhononVelocity",MaxAlong[Uph0[#1,#2][[1]]&]}
}];
Print["Done."];*)


(* ::Section:: *)
(*Export images*)

(*ExportPlot["2D_charge_plot.svg",totChargePlot];
ExportPlot["2D_heat_plot.svg",totHeatPlot];
ExportPlot["charge_profile.svg",chargeProfileSimplified];
ExportPlot["plots/heat_profile.svg",heatProfile];*)

Print["Exporting solutions..."];
points = T0["Coordinates"][[1]]["Coordinates"];
exportData = {#[[1]], #[[2]], T0@@#, V0@@#, (Uel0@@#)[[1]], (Uel0@@#)[[2]], (Uph0@@#)[[1]], (Uph0@@#)[[2]]}& /@ points;
Export[dir<>"solutions.csv",exportData,"TableHeadings"->{"x", "y", "T", "Veff", "u_ex", "u_ey", "u_px", "u_py"}];
Print["Done."];
