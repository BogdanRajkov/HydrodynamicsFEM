(* ::Package:: *)

BeginPackage["TunnelGeometry`"];
Needs["NDSolve`FEM`"];

\[CapitalOmega]::usage = "Return the region in which the equations are solved.";
emesh::usage = "Return the discretised mesh of the region where equations are solved.";
DirichletBCs::usage = "Return the set of boundary conditions appropriate for the chosen geometry.";
defaults::usage = "Default settings for plots.";
SetPlotFunctions::usage = "Set correct dimensions for plot functions.";
PlotAlong::usage = "";
PlotAcross::usage = "";
SlipFactor::usage = "";
SetSlipFactor::usage = "";
totalBoundary::usage = "";

Begin["Private`"];


(* ::Section::Initialization:: *)
(*(*(*(*(*(*(*Definition of the sample*)*)*)*)*)*)*)


VarQ=MatchQ[Head[#],Symbol]&;
VecVarQ[x_]:=MatchQ[Head[x@@{y,z}],List];
U[Ux_,Uy_]:={Ux[#1,#2], Uy[#1,#2]}&;


ClearAll[diskCentre,\[CapitalOmega],emesh]


(* ::Input::Initialization:: *)
diskCentre[a_,R_,d_]:={a+R-d,0};
\[CapitalOmega][{a_,b_,R_,d_}]:=RegionUnion[Disk[diskCentre[a,R,d],R],Rectangle[{-a,-b},{a,b}]];
(*Improve accuracy by adjusting these parameters*)
(*Michele used R/40 and AccuracyGoal->8 for publication*)
(*R/10 and AccuracyGoal->4 are fine for quick calculations*)
bmesh[{a_,b_,R_,d_},bLength_]:=BoundaryDiscretizeRegion[\[CapitalOmega][{a,b,R,d}],MaxCellMeasure->{"Length"->bLength},PrecisionGoal->4, Method -> "Continuation"];
emesh[{a_, b_, R_, d_}, viscBound_, bLength_, eLength_] := 
  ToElementMesh[bmesh[{a, b, R, d}, bLength], 
   MaxCellMeasure -> {"Length" -> eLength}, AccuracyGoal -> 6, 
   MeshQualityGoal -> 1,
   MeshRefinementFunction ->
    Function[{vertices, area},
     Block[{x, y, op}, {x, y} = Mean[vertices]; 
      op = Sqrt[R^2 - (R - d)^2];
      area > Max[
        (bLength/5)^2,
        If[Sqrt[(x - a)^2 + (Abs[y] - op)^2] < op/2, 
         Sqrt[(x - a)^2 + (Abs[y] - op)^2]*bLength/5, 1]
        ]
      ]
     ]
   ];
(*emesh[a_,b_,R_,d_]:=ToElementMesh[\[CapitalOmega][{a,b,R,d}],"MaxCellMeasure"->{"Length"->R/25.0},AccuracyGoal->6,MeshQualityGoal->1];*)

ClearAll[slipFactor,totalBoundary,setSlipFactor];
opening[a_,R_,d_]:=(R^2-(diskCentre[a,R,d][[1]]-a)^2)^0.5;
totalBoundary[a_,b_,R_,d_,viscBound_]:=
BooleanRegion[((#1 || #2) && !#3 && !#4 && !#5)&,{
Disk[diskCentre[a,R,d],R],
Rectangle[{-a,-b},{a,b}],
Disk[diskCentre[a,R,d],R-viscBound],Rectangle[{-a+viscBound,-b+viscBound},{a-viscBound,b-viscBound}],
Rectangle[{a/2,-opening[a,R,d]+viscBound},{a+R/2,opening[a,R,d]-viscBound}]}];
SetSlipFactor[{a_,b_,R_,d_},slipLength_,viscBound_]:=(
(SlipFactor[x_,y_]:=
If[RegionMember[#,{x,y}],slipLength,1];)&@totalBoundary[a,b,R,d,viscBound]);


(* ::Section::Initialization:: *)
(*(*(*(*(*(*(*Boundary Conditions*)*)*)*)*)*)*)


(* ::Input::Initialization::"Tags"-><|"PrefixPlus" -> <|Enabled -> False|>|>:: *)
ClearAll[DirichletBCs];

(*mixed fluid VTE*)
DirichletBCs[
T_?VarQ, Veff_?VarQ, U_?VecVarQ,
\[Delta]T_, \[Delta]V_, u0_]:={
DirichletCondition[{U[x,y]=={0.,0.}}, (ElementMarker!=#NoMarkers)&&(ElementMarker!=#NoMarkers-2)],
DirichletCondition[
  {Veff[x,y]==-\[Delta]V, T[x,y]==#Teq-\[Delta]T, U[x,y]=={0., u0}},
  ElementMarker==#NoMarkers-2
],
DirichletCondition[
  {Veff[x,y]==+\[Delta]V, T[x,y]==#Teq+\[Delta]T, U[x,y]=={0., u0}},
  ElementMarker==#NoMarkers
]}&;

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
\[Delta]T_, \[Delta]V_, ue0_, up0_]:={
DirichletCondition[{Uph[x,y]=={0.,0.}, Uel[x,y]=={0.,0.}}, (ElementMarker!=#NoMarkers)&&(ElementMarker!=#NoMarkers-2)],
DirichletCondition[
  {Veff[x,y]==-\[Delta]V, T[x,y]==#Teq-\[Delta]T,
  Uph[x,y]=={0., up0},
  Uel[x,y]=={0., ue0}},
  ElementMarker==#NoMarkers-2
],
DirichletCondition[
  {Veff[x,y]==+\[Delta]V, T[x,y]==#Teq+\[Delta]T,
  Uph[x,y]=={0., up0},
  Uel[x,y]=={0., ue0}},
  ElementMarker==#NoMarkers
]}&;


defaults[{a_,b_,R_,d_}]:={
AspectRatio->#2/#1,ImageSize->{#1*50,#2*50},Axes-> True,
AxesOrigin->{0,0},PlotRange->{{-b,diskCentre[a,R][[1]]+R},{-#2,#2}},FrameLabel->{"x (\[Mu]m)","y (\[Mu]m)"},
LabelStyle->Directive[12,Black,Plain]}&@@{R+b,R};
SetPlotFunctions[{a_,b_,R_,d_}]:=(ClearAll[PlotAlong,PlotAcross];
PlotAlong[var_,opt___]:=Plot[var[diskCentre[a,R],y],{y,-R,R},opt];
PlotAcross[var_,x_,opt___]:=Plot[var[diskCentre[a,R]-R*Cos[\[Theta]],diskCentre[a,R]-R*Sin[\[Theta]]],{\[Theta],0,2*Pi},opt]);


End[];
EndPackage[];
