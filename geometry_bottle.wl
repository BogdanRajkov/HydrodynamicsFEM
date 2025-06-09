(* ::Package:: *)

BeginPackage["BottleGeometry`"];
Needs["NDSolve`FEM`"];

\[CapitalOmega]::usage = "Return the region in which the equations are solved.";
emesh::usage = "Return the discretised mesh of the region where equations are sovled.";
DirichletBCs::usage = "Return the set of boundary conditions appropriate for the chosen geometry.";
defaults::usage = "Default settings for plots.";
SetPlotFunctions::usage = "";
PlotAlong::usage = "";
PlotAcross::usage = "";
SlipFactor::usage = "";
SetSlipFactor::usage = "";

Begin["`Private`"];


(* ::Section::Initialization:: *)
(*(*(*(*(*Definition of the sample*)*)*)*)*)


VarQ=MatchQ[Head[#],Symbol]&;
VecVarQ[x_]:=MatchQ[Head[x@@{y,z}],List];
U[Ux_,Uy_]:={Ux[#1,#2], Uy[#1,#2]}&;


(* ::Text::Initialization:: *)
(*(*(*(*(*Definition of the sample, which is infinite in the z direction. Dimensions are in micrometer and correspond to the maximum of the hydrodynamic effects in graphite,  see [M. Simoncelli, N. Marzari, and A. Cepellotti, Phys. Rev. X 10, 011019 (2020)] for details.*)*)*)*)*)


(* ::Input::Initialization:: *)
MainShape[length_, width_] :=
    ImplicitRegion[((0.0 <= x <= length) && (0.0 <= y <= width)) && (
        !(((0.0 <= x < length / 5) && (0.0 <= y < width / 3)) || ((0.0 <= x <
         length / 5) && (2 * width / 3 < y <= width)))), {x, y}];


(* ::Text::Initialization:: *)
(*(*(*(*(*We smoothen the corners at (3,3)\[Mu]m and (3,6)\[Mu]m with small circles, to reduce the numerical noise*)*)*)*)*)


(* ::Input::Initialization:: *)
HighDisk[l_, w_, r_] :=
    Disk[{l / 5 - r, 2 * w / 3 + r}, r, {3 / 2 * Pi, 2 * Pi}];

HighRect[l_, w_, r_] :=
    ImplicitRegion[(l / 5 - r <= x <= l / 5) && (2 * w / 3 <= y <= 2 
        * w / 3 + r), {x, y}];

ToAddHigh[l_, w_, r_] :=
    RegionDifference[HighRect[l, w, r], HighDisk[l, w, r]];

LowDisk[l_, w_, r_] :=
    Disk[{l / 5 - r, w / 3 - r}, r, {0, Pi / 2}];

LowRect[l_, w_, r_] :=
    ImplicitRegion[(l / 5 - r <= x <= l / 5) && ((w / 3 - r) <= y <= 
        (w / 3)), {x, y}];

ToAddLow[l_, w_, r_] :=
    RegionDifference[LowRect[l, w, r], LowDisk[l, w, r]];


(* ::Text::Initialization:: *)
(*(*(*(*(*Definition of the domain \[CapitalOmega] where we solve the viscous heat equations*)*)*)*)*)


(* ::Input::Initialization:: *)
\[CapitalOmega][{l_, w_}] :=
    RegionUnion[MainShape[l, w], ToAddLow[l, w, l / 75], ToAddHigh[l,
         w, l / 75]];

emesh[l_, w_] :=
    ToElementMesh[\[CapitalOmega][{l, w}], "MaxCellMeasure" -> {"Length" -> l / 40.0},
         AccuracyGoal -> 5, MeshQualityGoal -> 1, "BoundaryMeshGenerator" -> 
        {"BoundaryDiscretizeRegion"}];

SetSlipFactor[args__]:=(SlipFactor[x_,y_]:=1;);


(* ::Section::Initialization:: *)
(*(*(*(*(*Boundary Conditions*)*)*)*)*)


(* ::Input::Initialization::"Tags"-><|"PrefixPlus" -> <|Enabled -> False|>|>:: *)
(*mixed fluid VTE*)

DirichletBCs[T_?VarQ, Veff_?VarQ, U_?VecVarQ, \[Delta]T_?NumericQ, \[Delta]V_?NumericQ
    ] :=
    {DirichletCondition[{U[x, y][[1]] == 0., U[x, y][[2]] == 0.}, True
        ], DirichletCondition[{Veff[x, y] == -\[Delta]V, T[x, y] == #Teq - \[Delta]T}, ElementMarker
         == 3], DirichletCondition[{Veff[x, y] == +\[Delta]V, T[x, y] == #Teq + \[Delta]T},
         ElementMarker == 6]}&;

(*diffusive limit*)

DirichletBCs[T_?VarQ, Veff_?VarQ, \[Delta]T_?NumericQ, \[Delta]V_?NumericQ] :=
    {DirichletCondition[{Veff[x, y] == -\[Delta]V, T[x, y] == #Teq - \[Delta]T}, ElementMarker
         == 3], DirichletCondition[{Veff[x, y] == +\[Delta]V, T[x, y] == #Teq + \[Delta]T},
         ElementMarker == 6]}&;

(*VHE*)

DirichletBCs[T_?VarQ, U_?VecVarQ, \[Delta]T_?NumericQ] :=
    {DirichletCondition[{U[x, y][[1]] == 0., U[x, y][[2]] == 0.}, True
        ], DirichletCondition[{T[x, y] == #Teq - \[Delta]T}, ElementMarker == 3], DirichletCondition[
        {T[x, y] == #Teq + \[Delta]T}, ElementMarker == 6]}&;

(*bifluid VTE*)

DirichletBCs[T_?VarQ, Veff_?VarQ, Uph_?VecVarQ, Uel_?VecVarQ, \[Delta]T_?NumericQ,
     \[Delta]V_?NumericQ] :=
    {(*DirichletCondition[{Uph[x, y][[1]] == 0., Uph[x, y][[2]] == 0., 
        Uel[x, y][[1]] == 0., Uel[x, y][[2]] == 0.}, True],*) DirichletCondition[
        {Veff[x, y] == -\[Delta]V, T[x, y] == #Teq - \[Delta]T}, ElementMarker == 3], DirichletCondition[
        {Veff[x, y] == +\[Delta]V, T[x, y] == #Teq + \[Delta]T}, ElementMarker == 6]}&;


defaults[{length_,width_}]:={
AspectRatio->#2/#1,ImageSize->{#1/3*80,#2/3*80},Axes-> True,
AxesOrigin->{0,0},PlotRange->{{0,#1},{0,#2}},FrameLabel->{"x (\[Mu]m)","y (\[Mu]m)"},
TicksStyle->Directive[FontSize->10],
LabelStyle->Directive[14,Black,Plain]}&@@{length,width};
ClearAll[SetPlotFunctions];
SetPlotFunctions[{l_,w_}]:=(ClearAll[PlotAlong,PlotAcross];
PlotAlong[var_,opt___]:=Plot[var[x,w/2],{x,0,l},opt];
PlotAcross[var_,x_,opt___]:=Plot[var[x,y],{y,0,w},opt];
);


End[];
EndPackage[];
