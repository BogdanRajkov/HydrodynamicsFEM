(* ::Package:: *)

BeginPackage["BifluidVTE`"];
U::usage="";
VecVarQ::usage="";
VarQ::usage="";
ImportCSV::usage = "Import VTE parameters from a CSV file.";
AddAlpha::usage = "Add the \[Alpha] parameter to the parameter set.";
AddSlipViscosity::usage = "";
RemoveParameter::usage = "Remove a parameter from an Association.";
RemoveParameters::usage = "Remove several parameters from an Association.";
SetOptions::usage = "Set default options for plot functions.";
SetExportDirectory::usage = "Set the directory to which plots are exported.";
GetBifluidSolve::usage = "Get the function that numerically solves the bifluid VTE.";
GetVHESolve::usage = "Get the function that numerically solves the VHE.";
BifluidSolve::usage = "";
MixedFluidSolve::usage = "";
VHESolve::usage = "";
ExportPlot::usage = "";
ImportBallistic::usage = "";
AddCorrection::usage = "";


Begin["Private`"];



(* ::Title::Initialization:: *)
(*(*(*(*(*(*Steady-state solution of the viscous thermoelectric equations*)*)*)*)*)*)


(* ::Input::Initialization:: *)
Needs["NDSolve`FEM`"];
HM = ResourceFunction["HessianMatrix"];
H[f_] = HM[f[x, y], {x, y}];
(*Custom types for scalar and vector field variables, used for precise polymorphism*)
VarQ=MatchQ[Head[#],Symbol]&;
VecVarQ[x_]:=MatchQ[Head[x@@{y,z}],List];
U[Ux_,Uy_]:={Ux[#1,#2], Uy[#1,#2]}&;


(* ::Section::Initialization:: *)
(*(*(*(*(*(*Input from CSV file*)*)*)*)*)*)


(* ::Input::Initialization:: *)
ParseCSVEntry[file_,name_]:=ToExpression[file[name, 2]];
ParametersTemplate = <|
"We"->"chargeVelocityTensor",
"W0e"->"electronEnergyVelocityTensor","W0p"->"phononEnergyVelocityTensor",
"U"->"U","Ctot"->"specificHeat","Teq"->"temperature",
"\[Sigma]"->"electricalConductivity","\[Sigma]S"->"sigmaS", "\[Kappa]"->"thermalConductivity",
"\[Eta]es"->"electronViscosity", "\[Eta]ed" -> "crossViscosity", 
"\[Eta]ps" -> "phononViscosity", "\[Eta]pd" -> "crossViscosity",
"Dues"->"electronMomentumDissipationRate", "Dups"-> "phononMomentumDissipationRate",
"Dued"->"crossMomentumDissipationRate", "Dupd"->"crossMomentumDissipationRate",
"A"->"phononSpecificMomentum", "G"->"electronSpecificMomentum"
|>;
ImportCSV[file_]:=Map[ParseCSVEntry[file,#]&,ParametersTemplate];
AddAlpha[assoc_]:=AssociateTo[assoc,"\[Alpha]"->(#\[Sigma]S*#Teq)&@assoc];
SetAttributes[AddAlpha,HoldFirst];
RemoveParameter[assoc_,name_]:=Set[assoc[name],assoc[name]/.x_?NumericQ->0];
SetAttributes[RemoveParameter,HoldFirst];
RemoveParameters[assoc_,names_]:=Map[RemoveParameter[assoc,#]&,names];
SetAttributes[RemoveParameters,HoldFirst];
(*Returns {iijj, ijij, ijji}. The CSV viscosities are taken as correct: Phoebe's index bug (it writes
viscosity[i,j,l,k]) is fixed in convert_phoebe/phoebe2csv.py, so CSV files made before that fix
(2026-12-02) have the last two indices swapped and must be regenerated.*)
GetViscosityComponents[\[Eta]_]:={\[Eta][[1,1,2,2]],\[Eta][[1,2,1,2]],\[Eta][[1,2,2,1]]};
ViscosityFromComponents[{iijj_,ijij_,ijji_}]:=
{{{{#1+#2+#3,0},{0,#1}},{{0,#2},{#3,0}}},{{{0,#3},{#2,0}},{{#1,0},{0,#1+#2+#3}}}}&@@{iijj,ijij,ijji};
AddSlipViscosity[assoc_,lbl_]:=
(
    {a, b, c} = GetViscosityComponents[assoc[lbl]];
    {k, m, xi} = {a + (b+c)/2, (b+c)/2, (b-c)/2};
    Print[lbl, " ", k, " ", m, " ", xi];
    AssociateTo[assoc,lbl<>"NoSlip"->ViscosityFromComponents[{k, 0, 0}]];
    AssociateTo[assoc,lbl<>"Slip"->ViscosityFromComponents[{-m, m+xi, m-xi}]];
    ClearAll[a,b,c,k,m,xi];
)
SetAttributes[AddSlipViscosity,HoldFirst];

(* ::Text:: *)
(*Ballistic corrections*)


(* ::Input:: *)
BallisticTemplate=<|
"\[Sigma]"->#<>"ElectricalConductivity",
"\[Alpha]"->#<>"PeltierCoefficient","\[Sigma]S"->#<>"SigmaSeebeckCoefficient",
"\[Kappa]e"->#<>"ElectronThermalConductivity","\[Kappa]p"->#<>"PhononThermalConductivity",
"\[Eta]es"->#<>"ElectronViscosity","\[Eta]ps"->#<>"PhononViscosity",
"Dues"->#<>"ElectronMomentumDissipationRate",
"Dups"->#<>"PhononMomentumDissipationRate"
|>&@"ballisticSpecific";
ImportBallistic[file_]:=Map[ParseCSVEntry[file,#]&,BallisticTemplate];
ClearAll[GetCorrection];
ballisticLength[dims_] := 0.26*10^-6;
GetCorrection[lbl_,assoc_,dims_]:=assoc[lbl]*ballisticLength[dims];
GetCorrection[lbl_?StringContainsQ["Du"],assoc_,dims_]:=assoc[lbl]/ballisticLength[dims];
Matthiessen[a_,b_]:=Inverse[Inverse[a]+Inverse[b]];
(*GetCorrection["\[Kappa]",assoc_,dims_]:=Matthiessen[GetCorrection["\[Kappa]e",assoc,dims], GetCorrection["\[Kappa]p",assoc,dims]];*)
GetCorrection["\[Kappa]",assoc_,dims_]:=GetCorrection["\[Kappa]e",assoc,dims] + GetCorrection["\[Kappa]p",assoc,dims];
(*GetCorrection["\[Kappa]",assoc_,dims_]:=GetCorrection["\[Kappa]p",assoc,dims];*)
AddCorrection[par_,specBall_,dims_,lbl_]:=
AssociateTo[par,lbl->Matthiessen[par[lbl],GetCorrection[lbl,specBall,dims]]];
AddCorrection[par_,specBall_,dims_,lbl_]:=
AssociateTo[par,lbl->par[lbl]+GetCorrection[lbl,specBall,dims]] /; StringContainsQ[lbl, "Du"];
(*AddCorrection[par_,specBall_,dims_,lbl_]:=
AssociateTo[par,lbl->ViscosityFromComponents[1/(1/GetViscosityComponents[par[lbl]]+1/GetViscosityComponents[GetCorrection[lbl,specBall,dims]])]] /; StringContainsQ[lbl, "\[Eta]"];*)
AddCorrection[par_, specBall_, dims_, lbl_] := 
  (
    ratio = 
      Matthiessen[{{par[lbl][[1, 1, 1, 1]]}}, {{GetCorrection[lbl, specBall, dims][[1, 1, 1, 1]]}}][[1, 1]] 
      / par[lbl][[1, 1, 1, 1]]; 
    AssociateTo[par, lbl -> par[lbl]*ratio];
  ) /; StringContainsQ[lbl, "\[Eta]"];
SetAttributes[AddCorrection,HoldFirst];

(* ::Section::Initialization:: *)
(*Defining and solving the VTE*)


(* ::Text::Initialization:: *)
(*Viscous heat equations in the steady-state, see Eqs. (111-114) of [J. Coulter, B. Rajkov, M. Simoncelli, WIP (2024)]*)


(* ::Input::Initialization:: *)
ClearAll[ChargeConservation];
ChargeConservation[T_?VarQ,Veff_?VarQ]:=-Sum[#\[Sigma][[i,j]]*H[Veff][[i,j]]+(#\[Sigma]*#Seebeck)[[i,j]]*H[T][[i,j]],{i,2},{j,2}]&;
ChargeConservation[T_?VarQ,Veff_?VarQ,Ue_?VecVarQ, Up_?VecVarQ]:=
(ChargeConservation[T, Veff]@#
-Sum[#We[[j,i]]*Sqrt[#U*#G[[i]]]*Grad[Ue[x,y],{x,y}][[i,j]],{i,2},{j,2}])&;
(*Mixed fluid*)
ChargeConservation[T_?VarQ,Veff_?VarQ,U_?VecVarQ]:=(ChargeConservation[T, Veff, U, U]@#)&;


(* ::Input::Initialization:: *)
EnergyConservation[T_?VarQ, Veff_?VarQ]:=-Sum[#\[Alpha][[i,j]]*H[Veff][[i,j]]+#\[Kappa][[i,j]]*H[T][[i,j]],{i,2},{j,2}]&;
(*VHE*)
EnergyConservation[T_?VarQ,Up_?VecVarQ]:=(
-Sum[#\[Kappa][[i,j]]*H[T][[i,j]],{i,2},{j,2}]+Sum[#W0p[[j,i]]*Sqrt[#Ctot*#A[[i]]*#Teq]*Grad[Up[x,y],{x,y}][[i,j]],{i,2},{j,2}]
)&;
EnergyConservation[T_?VarQ,Veff_?VarQ,Ue_?VecVarQ,Up_?VecVarQ]:=(
EnergyConservation[T,Veff]@#
+Sum[#W0e[[j,i]]*Sqrt[#Ctot*#G[[i]]*#Teq]*Grad[Ue[x,y],{x,y}][[i,j]],{i,2},{j,2}]
+Sum[#W0p[[j,i]]*Sqrt[#Ctot*#A[[i]]*#Teq]*Grad[Up[x,y],{x,y}][[i,j]],{i,2},{j,2}]
)&;
(*Mixed fluid*)
EnergyConservation[T_?VarQ,Veff_?VarQ,U_?VecVarQ]:=(EnergyConservation[T, Veff, U, U]@#)&;


(* ::Input::Initialization:: *)
ClearAll[ElectronMomentumConservation,PhononMomentumConservation,MomentumConservation]
(*Diffusive*)
ElectronMomentumConservation[T_?VarQ,Veff_?VarQ,sf_]:={0,0}&;
PhononMomentumConservation[T_?VarQ,Veff_?VarQ,sf_]:={0,0}&;
(*VHE*)
PhononMomentumConservation[T_?VarQ,Up_?VecVarQ]:=Table[
Sum[#W0p[[j,i]]*Sqrt[#Ctot*#A[[i]]/#Teq]*Grad[T[x,y],{x,y}][[j]],{j,2}]
-sf[x,y]*Sum[#\[Eta]psSlip[[i,j,k,l]]*H[Up][[j,l,k]],{j,2},{k,2},{l,2}]
-Sum[#\[Eta]psNoSlip[[i,j,k,l]]*H[Up][[j,l,k]],{j,2},{k,2},{l,2}]
+Sum[#Dups[[i,j]]*Sqrt[#A[[i]]*#A[[j]]]*Up[x,y][[i]],{j,2}]
,{i,2}]&;
(*Bifluid*)
ElectronMomentumConservation[T_?VarQ,Veff_?VarQ,Ue_?VecVarQ,Up_?VecVarQ,sf_]:=Table[
Sum[#W0e[[j,i]]*Sqrt[#Ctot*#G[[i]]/#Teq]*Grad[T[x,y],{x,y}][[j]]
-#We[[j,i]]*Sqrt[#U*#G[[i]]]*Grad[Veff[x,y],{x,y}][[j]],{j,2}]
-sf[x,y]*Sum[#\[Eta]esSlip[[i,j,k,l]]*H[Ue][[j,l,k]],{j,2},{k,2},{l,2}]
-sf[x,y]*Sum[#\[Eta]edSlip[[i,j,k,l]]*H[Up][[j,l,k]],{j,2},{k,2},{l,2}]
-Sum[#\[Eta]esNoSlip[[i,j,k,l]]*H[Ue][[j,l,k]],{j,2},{k,2},{l,2}]
-Sum[#\[Eta]edNoSlip[[i,j,k,l]]*H[Up][[j,l,k]],{j,2},{k,2},{l,2}]
+Sum[#Dues[[i,j]]*Sqrt[#G[[i]]*#G[[j]]]*Ue[x,y][[i]]
+#Dued[[i,j]]*Sqrt[#G[[i]]*#A[[j]]]*Up[x,y][[i]],{j,2}],
{i,2}]&;
PhononMomentumConservation[T_?VarQ,Veff_?VarQ,Ue_?VecVarQ,Up_?VecVarQ,sf_]:=Table[
Sum[#W0p[[j,i]]*Sqrt[#Ctot*#A[[i]]/#Teq]*Grad[T[x,y],{x,y}][[j]],{j,2}]
-sf[x,y]*Sum[#\[Eta]psSlip[[i,j,k,l]]*H[Up][[j,l,k]],{j,2},{k,2},{l,2}]
-sf[x,y]*Sum[#\[Eta]pdSlip[[i,j,k,l]]*H[Ue][[j,l,k]],{j,2},{k,2},{l,2}]
-Sum[#\[Eta]psNoSlip[[i,j,k,l]]*H[Up][[j,l,k]],{j,2},{k,2},{l,2}]
-Sum[#\[Eta]pdNoSlip[[i,j,k,l]]*H[Ue][[j,l,k]],{j,2},{k,2},{l,2}]
+Sum[#Dups[[i,j]]*Sqrt[#A[[i]]*#A[[j]]]*Up[x,y][[i]]
+#Dupd[[i,j]]*Sqrt[#A[[i]]*#G[[j]]]*Ue[x,y][[i]],{j,2}],
{i,2}]&;

(*Coupled fluid VTE*)
MomentumConservation[T_?VarQ,Veff_?VarQ,U_?VecVarQ,sf_]:=
(ElectronMomentumConservation[T, Veff, U, U, sf]@# + PhononMomentumConservation[T, Veff, U, U, sf]@#)&;


(* ::Section::Initialization:: *)
(*Numerical Solver*)


(* ::Input::Initialization:: *)
ClearAll[BifluidSolve];

(*adjust options*)

FlattenVars[vars_] :=
    (vars /. ({a_[_, _], b_[_, _]}& -> {a, b})) // Flatten;

VecVarInterpolationOrder[{a_[_, _], b_[_, _]}&] :=
    {a -> 2, b -> 2};

InterpolationOrderHelper[vars_] :=
    Map[
            If[VecVarQ[#],
                VecVarInterpolationOrder[#]
                ,
                # -> 2
            ]&
            ,
            vars
        ] // Flatten;

BifluidSolve[vars_, bcs_, params_, reg_, sf_, goal_] := (
   NDSolveValue[
    {
     {
       (EnergyConservation @@ vars)[params],
       (ChargeConservation @@ vars)[params],
       (ElectronMomentumConservation @@ Append[vars, sf])[params],
       (PhononMomentumConservation @@ Append[vars, sf])[params]
       } == {0, 0, {0, 0}, {0, 0}},
     bcs
     }, 
    FlattenVars[vars], {x, y} \[Element] reg,
    Method -> {
      "FiniteElement", 
      "InterpolationOrder" -> InterpolationOrderHelper[vars],
      "IntegrationOrder" -> 5
      },
    AccuracyGoal -> goal,
    PrecisionGoal -> goal
    (*,WorkingPrecision -> 2goal*)
    ]
   );


MixedFluidSolve[vars_, bcs_, params_, reg_, sf_, goal_] := (
   NDSolveValue[
    {
     {
       (EnergyConservation @@ vars)[params],
       (ChargeConservation @@ vars)[params],
       (MomentumConservation @@ Append[vars, sf])[params]
     } == {0, 0, {0, 0}},
     bcs
    },
    FlattenVars[vars], {x, y} \[Element] reg,
    Method -> {
      "FiniteElement",
      "InterpolationOrder" -> InterpolationOrderHelper[vars],
      "IntegrationOrder" -> 5
      },
    AccuracyGoal -> goal,
    PrecisionGoal -> goal
    (*,WorkingPrecision -> 2goal*)
    ]
   );

VHESolve[vars_, bcs_, params_, reg_, sf_, goal_] := (
   NDSolveValue[
    {
     {
       (EnergyConservation @@ vars)[params],
       (PhononMomentumConservation @@ Append[vars, sf])[params]
     } == {0, {0, 0}},
     bcs
    },
    FlattenVars[vars], {x, y} \[Element] reg,
    Method -> {
      "FiniteElement",
      "InterpolationOrder" -> InterpolationOrderHelper[vars],
      "IntegrationOrder" -> 5
      },
    AccuracyGoal -> goal,
    PrecisionGoal -> goal
    (*,WorkingPrecision -> 2goal*)
    ]
   );

(* ::Section::Initialization:: *)
(*Plot Settings*)


(* ::Input::Initialization:: *)
stream={
StreamPoints->Fine,StreamStyle->White,StreamColorFunction->None,
Frame->True,FrameLabel->{"x (\[Mu]m)","y (\[Mu]m)"},FrameStyle->Directive[Black,FontSize->10]
};
SetOptions[
DensityPlot,ColorFunction->"LightTemperatureMap",
Exclusions->None,ClippingStyle->Automatic
];
SetOptions[StreamDensityPlot, stream];
SetOptions[BarLegend,LegendLayout->"Column",LabelStyle->Directive[12,Black,Plain]];
(*colorscheme nipyspectral used in [M. Simoncelli, N. Marzari, and A. Cepellotti, PRX 10, 011019, (2020)]*)
ColorData[1];
maxVal=0.01;
new={{"NipySpectral","",{}},{"Gradients"},1,{0,1},
{RGBColor[0,0,0],
RGBColor[123/255,29/255,134/255],RGBColor[16/255,34/255,174/255],
RGBColor[0/255,108/255,211/255],RGBColor[0/255,157/255,172/255],
RGBColor[0/255,151/255,72/255],RGBColor[0/255,190/255,42/255],
RGBColor[0/255,248/255,55/255],RGBColor[239/255,229/255,55/255],
RGBColor[255/255,119/255,35/255],RGBColor[231/255,25/255,20/255]},""};
AppendTo[DataPaclets`ColorDataDump`colorSchemes,new];
AppendTo[DataPaclets`ColorDataDump`colorSchemeNames,new[[1,1]]];


(* ::Input::Initialization:: *)
ClearAll[SetPlotFunctions,SetExportDirectory];
SetExportDirectory[dir_]:=(ClearAll[ExportPlot];ExportPlot[name_,plot_]:=(
Export[dir<>name<>".jpg",plot];
Export[dir<>name<>".svg",plot];
));


(* ::Input::Initialization:: *)
End[];
EndPackage[];
