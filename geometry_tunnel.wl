(* ::Package:: *)

BeginPackage["TunnelGeometry`"];
Needs["NDSolve`FEM`"];

\[CapitalOmega]::usage = "Return the region in which the equations are solved.";
emesh::usage = "Return the discretised mesh of the region where equations are sovled.";
DirichletBCs::usage = "Return the set of boundary conditions appropriate for the chosen geometry.";
defaults::usage = "Default settings for plots.";
SetPlotFunctions::usage = "Set correct dimensions for plot functions.";
PlotAlong::usage = "";
PlotAcross::usage = "";
SlipFactor::usage = "";
SetSlipFactor::usage = "";

Begin["`Private`"];


(* ::Section::Initialization:: *)
(*(*(*(*(*(*Definition of the sample*)*)*)*)*)*)


VarQ=MatchQ[Head[#],Symbol]&;
VecVarQ[x_]:=MatchQ[Head[x@@{y,z}],List];
U[Ux_,Uy_]:={Ux[#1,#2], Uy[#1,#2]}&;


ClearAll[diskCentre,\[CapitalOmega],emesh]


(* ::Input::Initialization:: *)
diskCentre[a_,R_,d_]:={a+R-d,0};
\[CapitalOmega][{a_,b_,R_,d_}]:=RegionUnion[Disk[diskCentre[a,R,d],R],Rectangle[{-a,-b},{a,b}]];
emesh[{a_,b_,R_,d_}]:=ToElementMesh[\[CapitalOmega][{a,b,R,d}],
"MaxCellMeasure"->{"Length"->R/10.0},
AccuracyGoal->6,MeshQualityGoal->1];

ClearAll[slipFactor,totalBoundary,setSlipFactor];
opening[a_,R_]:=(R^2-(diskCentre[a,R][[1]]-a)^2)^0.5;
totalBoundary[a_,b_,R_,d_viscBound _]:=
BooleanRegion[(#1||#2)&&!(#3||#4||#5)&,{
Disk[diskCentre[a,R,d],R],
Rectangle[{-a,-b},{a,b}],
Disk[diskCentre[a,R,d],R-viscBound],Rectangle[{-a+viscBound,-b+viscBound},{a-viscBound,b-viscBound}],
Rectangle[{a/2,-3opening[a,R]/4},{a+R/2,3opening[a,R]/4}]}];
SetSlipFactor[{a_,b_,R_,d_},slipLength_,viscBound_]:=(
(SlipFactor[x_,y_]:=
If[RegionMember[#,{x,y}],slipLength,1];)&@totalBoundary[a,b,R,d,viscBound]);


(* ::Section::Initialization:: *)
(*(*(*(*(*(*Boundary Conditions*)*)*)*)*)*)


(* ::Input::Initialization::"Tags"-><|"PrefixPlus" -> <|Enabled -> False|>|>:: *)
ClearAll[DirichletBCs];

(*mixed fluid VTE*)
DirichletBCs[T_?VarQ,Veff_?VarQ,U_?VecVarQ,\[Delta]T_?NumericQ,\[Delta]V_?NumericQ]:={
DirichletCondition[{U[x,y][[1]]==0.,U[x,y][[2]]==0.},True],
DirichletCondition[{Veff[x,y]==-\[Delta]V,T[x,y]==#Teq-\[Delta]T},ElementMarker==#NoMarkers-2],
DirichletCondition[{Veff[x,y]==+\[Delta]V,T[x,y]==#Teq+\[Delta]T},ElementMarker==#NoMarkers]}&;

(*diffusive limit*)
DirichletBCs[T_?VarQ,Veff_?VarQ,\[Delta]T_?NumericQ,\[Delta]V_?NumericQ]:={
DirichletCondition[{Veff[x,y]==-\[Delta]V,T[x,y]==#Teq-\[Delta]T},ElementMarker==#NoMarkers-2],
DirichletCondition[{Veff[x,y]==+\[Delta]V,T[x,y]==#Teq+\[Delta]T},ElementMarker==#NoMarkers]}&;

(*VHE*)
DirichletBCs[T_?VarQ,U_?VecVarQ,\[Delta]T_?NumericQ]:={
DirichletCondition[{U[x,y][[1]]==0.,U[x,y][[2]]==0.},True],
DirichletCondition[{T[x,y]==#Teq-\[Delta]T},ElementMarker==#NoMarkers-2],
DirichletCondition[{T[x,y]==#Teq+\[Delta]T},ElementMarker==#NoMarkers]}&;

(*bifluid VTE*)
DirichletBCs[
T_?VarQ, Veff_?VarQ, Uph_?VecVarQ, Uel_?VecVarQ,
\[Delta]T_, \[Delta]V_]:={
DirichletCondition[
{Uph[x,y][[1]]==0., Uph[x,y][[2]]==0., Uel[x,y][[1]]==0., Uel[x,y][[2]]==0.}, True],
DirichletCondition[{Veff[x,y]==-\[Delta]V,T[x,y]==#Teq-\[Delta]T},ElementMarker==#NoMarkers-2],
DirichletCondition[{Veff[x,y]==+\[Delta]V,T[x,y]==#Teq+\[Delta]T},ElementMarker==#NoMarkers]}&;


defaults[{a_,b_,R_,d_}]:={
AspectRatio->#2/#1,ImageSize->{#1*50,#2*50},Axes-> True,
AxesOrigin->{0,0},PlotRange->{{-b,diskCentre[a,R][[1]]+R},{-#2,#2}},FrameLabel->{"x (\[Mu]m)","y (\[Mu]m)"},
LabelStyle->Directive[12,Black,Plain]}&@@{R+b,R};
SetPlotFunctions[{a_,b_,R_,d_}]:=(ClearAll[PlotAlong,PlotAcross];
PlotAlong[var_,opt___]:=Plot[var[diskCentre[a,R],y],{y,-R,R},opt];
PlotAcross[var_,x_,opt___]:=Plot[var[diskCentre[a,R]-R*Cos[\[Theta]],diskCentre[a,R]-R*Sin[\[Theta]]],{\[Theta],0,2*Pi},opt]);


End[];
EndPackage[];


{a,b,R,d}={0.5,1.25,1,0.01};
dims={a,b,R,d};


emesh[dims]["Wireframe"["MeshElement"->"BoundaryElements","MeshElementMarkerStyle"->Black]]
