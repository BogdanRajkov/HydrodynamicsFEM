(* ::Package:: *)

BeginPackage["StarGeometry`"];
Needs["NDSolve`FEM`"];

\[CapitalOmega]::usage = "\[CapitalOmega][dims] is the region in which the equations are solved.";
emesh::usage = "emesh[dims, viscBound, bLength, eLength] is the element mesh: cells of size ~bLength within viscBound of the boundary, growing to eLength in the interior.";
DirichletBCs::usage = "Return the set of boundary conditions appropriate for the chosen geometry.";
defaults::usage = "Default settings for plots.";
SetPlotFunctions::usage = "Set correct dimensions for plot functions.";
PlotAlong::usage = "";
PlotAcross::usage = "";
SlipFactor::usage = "SlipFactor[x, y] multiplies the slip part of the viscosities; set by SetSlipFactor.";
SetSlipFactor::usage = "SetSlipFactor[dims, slipLength, viscBound] sets SlipFactor to slipLength within viscBound of the boundary and to 1 elsewhere.";
totalBoundary::usage = "totalBoundary[dims] is the boundary of \[CapitalOmega][dims] as a mesh of line segments.";
boundaryDistance::usage = "boundaryDistance[dims] is a function giving the distance of a point from the boundary.";
CrossSections::usage = "CrossSections[dims] gives the cross sections at 20% and 80% of each channel.";
TerminalQ::usage = "TerminalQ[dims, name][x, y] is True on the terminal name (\"upper\", \"lower\" or \"wide\").";

Begin["Private`"];


(* ::Text:: *)
(*Fluid-mixing ("star") device of Appendix F, Fig. 7: a wide channel of length l and width w, x\[Element][0, l],*)
(*y\[Element][-w/2, w/2], fed by two thin arms joining it at x = 0. The upper arm (length l1, width w1) is tilted*)
(*up by \[Alpha] and pivots about (0, w/2-w1); the lower arm (length l2, width w2) is tilted down by \[Beta] and pivots*)
(*about (0, w2-w/2). The arm lengths are measured along their inner edges, from the pivot.*)
(*dims = {{l, w}, {l1, w1, \[Alpha]}, {l2, w2, \[Beta]}}. Same construction as VTE_star.m, shifted down by w/2 so that the*)
(*wide channel is centred on y = 0. Fig. 7: {{3, 2}, {5, 1, \[Pi]/10}, {5, 1, \[Pi]/10}}.*)
(*Terminals: the far ends of the two arms and the right end (x = l) of the wide channel.*)


VarQ=MatchQ[Head[#],Symbol]&;
VecVarQ[x_]:=MatchQ[Head[x@@{y,z}],List];
U[Ux_,Uy_]:={Ux[#1,#2], Uy[#1,#2]}&;


ClearAll[\[CapitalOmega],emesh,bmesh,MainShape,armPolygon,pivots,directions,TerminalQ,CrossSections];

rotate[p_, \[Theta]_, c_] := c + RotationMatrix[\[Theta]] . (p - c);
armPolygon[{{x1_, y1_}, {x2_, y2_}}, \[Theta]_, c_] :=
  Polygon[rotate[#, \[Theta], c] & /@ {{x1, y1}, {x2, y1}, {x2, y2}, {x1, y2}}];

pivots[{{l_, w_}, {l1_, w1_, \[Alpha]_}, {l2_, w2_, \[Beta]_}}] := {{0, w/2 - w1}, {0, w2 - w/2}};
(*outward unit vectors along the upper and lower arm*)
directions[{{l_, w_}, {l1_, w1_, \[Alpha]_}, {l2_, w2_, \[Beta]_}}] := {{-Cos[\[Alpha]], Sin[\[Alpha]]}, {-Cos[\[Beta]], -Sin[\[Beta]]}};

MainShape[{{l_, w_}, {l1_, w1_, \[Alpha]_}, {l2_, w2_, \[Beta]_}}] := RegionUnion[
  (*upper arm, cut at the bottom of the wide channel as in VTE_star.m*)
  RegionIntersection[
   armPolygon[{{-l1, w/2 - w1}, {0, w/2}}, -\[Alpha], {0, w/2 - w1}],
   Rectangle[{-2 (l + l1 + l2), -w/2}, {l, 2 (l + l1 + l2)}]],
  armPolygon[{{-l2, -w/2}, {0, w2 - w/2}}, \[Beta], {0, w2 - w/2}],
  Rectangle[{0, -w/2}, {l, w/2}]
  ];
\[CapitalOmega][dims_] := MainShape[N[dims]];

(*Terminals, identified geometrically rather than by element marker so that they do not depend on how the mesh
generator numbers the boundary segments.*)
terminalTol = 10^-6;
TerminalQ[dims_, "wide"] := Function[{x, y}, x >= dims[[1, 1]] - terminalTol];
TerminalQ[dims_, "upper"] := Function[{x, y},
   ({x, y} - pivots[dims][[1]]) . directions[dims][[1]] >= dims[[2, 1]] - terminalTol];
TerminalQ[dims_, "lower"] := Function[{x, y},
   ({x, y} - pivots[dims][[2]]) . directions[dims][[2]] >= dims[[3, 1]] - terminalTol];

(*Cross sections at 20% and 80% along each channel, as in VTE_star.m: {upper arm, lower arm, wide channel},
each a pair of Line segments.*)
CrossSections[dims : {{l_, w_}, {l1_, w1_, \[Alpha]_}, {l2_, w2_, \[Beta]_}}] := Module[{p, u, n, sec},
   {p, u} = {pivots[dims], directions[dims]};
   (*unit vectors across each arm, from its inner edge to its outer edge*)
   n = {{Sin[\[Alpha]], Cos[\[Alpha]]}, {Sin[\[Beta]], -Cos[\[Beta]]}};
   sec[i_, len_, wid_, f_] := Line[{p[[i]] + f len u[[i]], p[[i]] + f len u[[i]] + wid n[[i]]}];
   {
    {sec[1, l1, w1, 0.8], sec[1, l1, w1, 0.2]},
    {sec[2, l2, w2, 0.8], sec[2, l2, w2, 0.2]},
    {Line[{{0.2 l, -w/2}, {0.2 l, w/2}}], Line[{{0.8 l, -w/2}, {0.8 l, w/2}}]}
   }];


(* ::Text:: *)
(*Mesh: the boundary is discretised with segments of length bLength; cells are kept at ~bLength within viscBound*)
(*of the boundary (the slip layer, where the viscosity changes abruptly) and grow linearly with the distance from*)
(*it up to eLength in the interior.*)


ClearAll[totalBoundary, boundaryDistance];
bmesh[dims_, bLength_] := BoundaryDiscretizeRegion[\[CapitalOmega][dims],
   MaxCellMeasure -> {"Length" -> bLength}, PrecisionGoal -> 4];
totalBoundary[dims_] := totalBoundary[dims] =
   RegionBoundary[BoundaryDiscretizeRegion[\[CapitalOmega][dims]]];
boundaryDistance[dims_] := boundaryDistance[dims] = RegionDistance[totalBoundary[dims]];

targetLength[d_, viscBound_, bLength_, eLength_] :=
  If[d < viscBound, bLength, Min[eLength, bLength + (d - viscBound)/2]];

emesh[dims_, viscBound_, bLength_, eLength_] := Module[{dist = boundaryDistance[dims]},
   ToElementMesh[bmesh[dims, bLength],
    MaxCellMeasure -> {"Length" -> eLength},
    AccuracyGoal -> 6, MeshQualityGoal -> 1,
    MeshRefinementFunction -> Function[{vertices, area},
      Block[{h},
       (*use the vertex closest to the boundary, so that cells straddling the edge of the slip layer are fine too*)
       h = targetLength[Min[dist /@ vertices], viscBound, bLength, eLength];
       area > Sqrt[3]/4 h^2]]
    ]];


(* ::Text:: *)
(*Slip layer: within viscBound of any boundary (terminals included, as in the tunnel geometry) the slip part of the*)
(*viscosity is multiplied by slipLength.*)


(*The layer is written out as an explicit condition in x and y (a union of "capsules", one per boundary segment),
so that, like the tunnel's, SlipFactor[x, y] evaluates symbolically and NDSolve compiles it once instead of calling
back into RegionDistance at every quadrature point. It is the same set as boundaryDistance[dims][{x, y}] < viscBound.*)
ClearAll[SetSlipFactor, SlipFactor, nearSegment, slipLayerCondition];
nearSegment[{p_, q_}, d_, {x_, y_}] := Module[{v = q - p, len2, s, c},
   len2 = v . v;
   s = ({x, y} - p) . v;                   (*projection along the segment, times |v|*)
   c = ({x, y} - p) . {-v[[2]], v[[1]]};   (*distance from its line, times |v|*)
   (0 <= s <= len2 && c^2 < d^2 len2) || ({x, y} - p) . ({x, y} - p) < d^2];
slipLayerCondition[dims_, viscBound_, {x_, y_}] :=
  Or @@ (nearSegment[#, viscBound, {x, y}] & /@ MeshPrimitives[totalBoundary[dims], 1][[All, 1]]);
SetSlipFactor[dims_, slipLength_, viscBound_] := Module[{cond},
   ClearAll[SlipFactor];
   cond = slipLayerCondition[dims, viscBound, {Global`x, Global`y}];
   SlipFactor[x_, y_] = If[cond, slipLength, 1] /. {Global`x -> x, Global`y -> y};
   ];


(* ::Section:: *)
(*Boundary Conditions*)


(* ::Text:: *)
(*As in Fig. 7: the upper arm is at Teq + dT and 0 V, the lower arm at Teq and -dV, the wide channel at Teq - dT*)
(*and +dV (dT = 5 K, dV = 5 mV in Fig. 7). All other boundaries are adiabatic and electrically insulating. In the*)
(*VTE, drift velocities vanish on every boundary, terminals included (no-slip), so the inflow velocities ue0, up0*)
(*and u0 of the tunnel interface must be 0. These functions take the dims as an extra first argument.*)


ClearAll[DirichletBCs, thermoelectricBCs, checkNoInflow];
thermoelectricBCs[dims_, T_, Veff_, \[Delta]T_, \[Delta]V_, Teq_] := {
   DirichletCondition[{Veff[x, y] == 0, T[x, y] == Teq + \[Delta]T}, TerminalQ[dims, "upper"][x, y]],
   DirichletCondition[{Veff[x, y] == -\[Delta]V, T[x, y] == Teq}, TerminalQ[dims, "lower"][x, y]],
   DirichletCondition[{Veff[x, y] == \[Delta]V, T[x, y] == Teq - \[Delta]T}, TerminalQ[dims, "wide"][x, y]]
   };
checkNoInflow[us__] := If[AnyTrue[{us}, # != 0 &],
   Print["Star geometry: inflow velocities must be 0 (no-slip on all boundaries); got ", {us}]; Exit[1]];

(*mixed fluid VTE*)
DirichletBCs[dims_, T_?VarQ, Veff_?VarQ, U_?VecVarQ, \[Delta]T_, \[Delta]V_, u0_] := (checkNoInflow[u0];
   Join[{DirichletCondition[U[x, y] == {0., 0.}, True]},
    thermoelectricBCs[dims, T, Veff, \[Delta]T, \[Delta]V, #Teq]]) &;

(*diffusive limit*)
DirichletBCs[dims_, T_?VarQ, Veff_?VarQ, \[Delta]T_?NumericQ, \[Delta]V_?NumericQ] :=
  thermoelectricBCs[dims, T, Veff, \[Delta]T, \[Delta]V, #Teq] &;

(*bifluid VTE*)
DirichletBCs[dims_, T_?VarQ, Veff_?VarQ, Uph_?VecVarQ, Uel_?VecVarQ, \[Delta]T_, \[Delta]V_, ue0_, up0_] :=
  (checkNoInflow[ue0, up0];
   Join[{DirichletCondition[{Uph[x, y] == {0., 0.}, Uel[x, y] == {0., 0.}}, True]},
    thermoelectricBCs[dims, T, Veff, \[Delta]T, \[Delta]V, #Teq]]) &;


(* ::Section:: *)
(*Plots*)


defaults[dims : {{l_, w_}, {l1_, w1_, \[Alpha]_}, {l2_, w2_, \[Beta]_}}] := Module[{xmin, ymax, ymin},
   xmin = -Max[l1 Cos[\[Alpha]] + w1 Sin[\[Alpha]], l2 Cos[\[Beta]] + w2 Sin[\[Beta]]];
   ymax = Max[w/2, w/2 - w1 + l1 Sin[\[Alpha]] + w1 Cos[\[Alpha]]];
   ymin = Min[-w/2, w2 - w/2 - l2 Sin[\[Beta]] - w2 Cos[\[Beta]]];
   {AspectRatio -> Automatic, ImageSize -> {(l - xmin) 50, (ymax - ymin) 50}, Axes -> True,
    AxesOrigin -> {0, 0}, PlotRange -> {{xmin, l}, {ymin, ymax}}, FrameLabel -> {"x (\[Mu]m)", "y (\[Mu]m)"},
    LabelStyle -> Directive[12, Black, Plain]}];
SetPlotFunctions[{{l_, w_}, __}] := (ClearAll[PlotAlong, PlotAcross];
   PlotAlong[var_, opt___] := Plot[var[x, 0], {x, 0, l}, opt];
   PlotAcross[var_, x0_, opt___] := Plot[var[x0, y], {y, -w/2, w/2}, opt]);


End[];
EndPackage[];
