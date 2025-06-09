#!/usr/bin/env wolframscript
dir = DirectoryName @ $InputFileName;

Needs["NDSolve`FEM`"];
(* ::Input::Initialization:: *)
Get[dir<>"../../../geometry_tunnel.wl"];

(* ::Input::Initialization:: *)
ClearAll[path,DataDirectory,Data,length,width];
ClearAll[T,V,Uex,Uey,Upx,Upy,T0,V0,Uex0,Uey0,Upx0,Upy0,Uel0,Uph0,T0Diff,V0Diff,TVHE,UphVHE,UpxVHE,UpyVHE];
ClearAll[Qdelta,QEl,QPh,QTot,Jdelta,JD,JTot];

(* ::Input::InitVialization:: *)
DataDirectory = dir<>"../../../";
Data=Import[DataDirectory<>"/coupled_transport_isotropic.csv", "Dataset", HeaderLines->{0,1}];
Parameters=Composition[AddAlpha,ImportCSV][Data];
dims={0.5, 1.25, !R, 0.01}*!factor;
{a,b,R,d}=dims;
AssociateTo[Parameters,"NoMarkers"->Max[NDSolve`FEM`ElementMarkers[emesh[dims]["BoundaryElements"]]]]
Print["Import done."]

(* ::Input::Initialization:: *)
{\[Delta]T,\[Delta]V,suffix}={!dT,!dV,!suffix};

Export[dir<>"boundary.png", ToElementMesh[totalBoundary[a, b, R, d, 0.1]]["Wireframe"]];
Export[dir<>"mesh.png", emesh[dims]["Wireframe"]];
