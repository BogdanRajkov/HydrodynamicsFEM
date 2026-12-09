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

Print["test"];
BallisticData=Import[DataDirectory<>"/specific_ballistic_corrections.csv", "Dataset", HeaderLines->{0,1}];
BallisticParameters=ImportBallistic[BallisticData];
Print[?AddCorrection];
Print["test"];
Print["test"];
Print[Parameters];
Print[BallisticParameters];
AddCorrection[Parameters,BallisticParameters,dims,#]& /@ {"\[Sigma]", "\[Kappa]", "\[Alpha]", "\[Eta]es", "\[Eta]ps", "Dues", "Dups"} 
Print["test"];
Print["test"];
Print["test"];
Print[Parameters];
