(* ::Package:: *)

BeginPackage["BifluidVTE`"];
U::usage="";
VecVarQ::usage="";
VarQ::usage="";
ImportCSV::usage = "Import VTE parameters from a CSV file.";
AddAlpha::usage = "Add the \[Alpha] parameter to the parameter set.";
RemoveParameter::usage = "Remove a parameter from an Association.";
RemoveParameters::usage = "Remove several parameters from an Association.";
SetOptions::usage = "Set default options for plot functions.";
SetExportDirectory::usage = "Set the directory to which plots are exported.";
GetBifluidSolve::usage = "Get the function that numerically solves the bifluid VTE.";
GetVHESolve::usage = "Get the function that numerically solves the VHE.";
BifluidSolve::usage = "";
VHESolve::usage = "";
ExportPlot::usage = "";

Begin["`Private`"];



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
"\[Sigma]"->"electricalConductivity","Seebeck"->"seebeckCoefficient", "\[Kappa]"->"thermalConductivity",
"\[Eta]es"->"electronViscosity", "\[Eta]ed" -> "dragViscosity", 
"\[Eta]ps" -> "phononViscosity", "\[Eta]pd" -> "dragViscosity",
"Dues"->"electronMomentumDissipationRate", "Dups"-> "phononMomentumDissipationRate",
"Dued"->"dragMomentumDissipationRate", "Dupd"->"dragMomentumDissipationRate",
"A"->"phononSpecificMomentum", "G"->"electronSpecificMomentum"
|>;
ImportCSV[file_]:=Map[ParseCSVEntry[file,#]&,ParametersTemplate];
AddAlpha[assoc_]:=AssociateTo[assoc,"\[Alpha]"->(#Seebeck*#\[Sigma]*#Teq)&@assoc];
AddSigmaSeebeck[assoc_]:=AssociateTo[assoc,"\[Sigma]S"->(#\[Sigma]*#Seebeck)&@assoc];
SetAttributes[AddSeebeck,HoldFirst];
SetAttributes[AddAlpha,HoldFirst];
RemoveParameter[assoc_,name_]:=Set[assoc[name],assoc[name]/.x_?NumericQ->0];
SetAttributes[RemoveParameter,HoldFirst];
RemoveParameters[assoc_,names_]:=Map[RemoveParameter[assoc,#]&,names];
SetAttributes[RemoveParameters,HoldFirst];
GetViscosityComponents[\[Eta]_]:={\[Eta][[1,1,2,2]],\[Eta][[1,2,1,2]],\[Eta][[1,2,2,1]]};
ViscosityFromComponents[iijj_,ijij_,ijji_]:=
{{{{#1+#2+#3,0},{0,#1}},{{0,#2},{#3,0}}},{{{0,#3},{#2,0}},{{#1,0},{0,#1+#2+#3}}}}&@@{iijj,ijij,ijji};


(* ::Text:: *)
(*Ballistic corrections*)


(* ::Input:: *)
(*BallisticTemplate=<|*)
(*"\[Sigma]"->#<>"ElectricalConductivity",*)
(*"\[Alpha]"->#<>"PeltierCoefficient","\[Sigma]S"->#<>"sigmaSeebeckCoefficient",*)
(*"\[Kappa]e"->#<>"ElectronThermalConductivity","\[Kappa]p"->#<>"PhononThermalConductivity",*)
(*"\[Eta]es"->#<>"ElectronViscosity","\[Eta]ps"->#<>"PhononViscosity",*)
(*"Dues"->#<>"ElectronMomentumDissipationRate",*)
(*"Dups"->#<>"PhononMomentumDissipationRate"*)
(*|>&@"ballisticSpecific";*)
(*ImportBallistic[file_]:=Map[ParseCSVEntry[file,#]&,BallisticTemplate];*)
(*ClearAll[GetCorrection];*)
(*GetCorrection[lbl_,assoc_,dims_]:=assoc[lbl]*dims[[1]];*)
(*GetCorrection[lbl_?StringContainsQ["Du"],assoc_,dims_]:=assoc[lbl]/dims[[1]];*)
(*GetCorrection["\[Kappa]",assoc_,dims_]:=GetCorrection["\[Kappa]e",assoc,dims]+GetCorrection["\[Kappa]p",assoc,dims];*)
(*Matthiessen[a_,b_]:=Inverse[Inverse[a]+Inverse[b]];*)
(*AddCorrection[par_,specBall_,dims_,lbl_]:=*)
(*AssociateTo[par,lbl->Matthiessen[par[lbl],GetCorrection[lbl,specBall,dims]]];*)
(*AddCorrection[par_,specBall_,dims_,lbl_?StringContainsQ["Du"]]:=*)
(*AssociateTo[par,lbl->par[lbl]+GetCorrection[lbl,specBall,dims]];*)
(*AddCorrection[par_,specBall_,dims_,lbl_?StringContainsQ["\[Eta]"]]:=*)
(*AssociateTo[par,lbl->ViscosityFromComponents[1/*)
(*(1/GetViscosityComponents[par[lbl]]+1/GetViscosityComponents[GetCorrection[lbl,specBall,dims]])]];*)
(*SetAttributes[AddCorrection,HoldFirst];*)


(* ::Input:: *)
(*path = StringJoin[NotebookDirectory[], "../../graphite/CoupledTransportData/ntype/1e20/70K/el.279.ph.31/"]; *)
(*Data = Import[StringJoin[path, "coupled_transport_isotropic.csv"], "Dataset", HeaderLines -> {0, 1}]; *)
(*BallisticData = Import[StringJoin[path, "specific_ballistic_corrections.csv"], "Dataset", HeaderLines -> {0, 1}]; *)
(*Par = ImportCSV[Data]; *)
(*BallPar = ImportBallistic[BallisticData];*)


Par=<|"\[Eta]"->ViscosityFromComponents[2,3,4]|>
BallPar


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


(* ::Input::Initialization:: *)
ClearAll[ElectronMomentumConservation,PhononMomentumConservation,MomentumConservation]
(*Diffusive*)
ElectronMomentumConservation[T_?VarQ,Veff_?VarQ,sf_]:={0,0}&;
PhononMomentumConservation[T_?VarQ,Veff_?VarQ,sf_]:={0,0}&;
(*VHE*)
PhononMomentumConservation[T_?VarQ,Up_?VecVarQ]:=Table[
Sum[#W0p[[j,i]]*Sqrt[#Ctot*#A[[i]]/#Teq]*Grad[T[x,y],{x,y}][[j]],{j,2}]
-Sum[#\[Eta]ps[[i,j,k,l]]*H[Up][[j,l,k]],{j,2},{k,2},{l,2}]
+Sum[#Dups[[i,j]]*Sqrt[#A[[i]]*#A[[j]]]*Up[x,y][[i]],{j,2}]
,{i,2}]&;
(*Bifluid*)
ElectronMomentumConservation[T_?VarQ,Veff_?VarQ,Ue_?VecVarQ,Up_?VecVarQ,sf_]:=Table[
Sum[#W0e[[j,i]]*Sqrt[#Ctot*#G[[i]]/#Teq]*Grad[T[x,y],{x,y}][[j]]
-#We[[j,i]]*Sqrt[#U*#G[[i]]]*Grad[Veff[x,y],{x,y}][[j]],{j,2}]
-sf[x,y]*Sum[#\[Eta]es[[i,j,k,l]]*H[Ue][[j,l,k]],{j,2},{k,2},{l,2}]
-sf[x,y]*Sum[#\[Eta]ed[[i,j,k,l]]*H[Up][[j,l,k]],{j,2},{k,2},{l,2}]
+Sum[#Dues[[i,j]]*Sqrt[#G[[i]]*#G[[j]]]*Ue[x,y][[i]]
+#Dued[[i,j]]*Sqrt[#G[[i]]*#A[[j]]]*Up[x,y][[i]],{j,2}],
{i,2}]&;
PhononMomentumConservation[T_?VarQ,Veff_?VarQ,Ue_?VecVarQ,Up_?VecVarQ,sf_]:=Table[
Sum[#W0p[[j,i]]*Sqrt[#Ctot*#A[[i]]/#Teq]*Grad[T[x,y],{x,y}][[j]],{j,2}]
-sf[x,y]*Sum[#\[Eta]ps[[i,j,k,l]]*H[Up][[j,l,k]],{j,2},{k,2},{l,2}]
-sf[x,y]*Sum[#\[Eta]pd[[i,j,k,l]]*H[Ue][[j,l,k]],{j,2},{k,2},{l,2}]
+Sum[#Dups[[i,j]]*Sqrt[#A[[i]]*#A[[j]]]*Up[x,y][[i]]
+#Dupd[[i,j]]*Sqrt[#A[[i]]*#G[[j]]]*Ue[x,y][[i]],{j,2}],
{i,2}]&;
(*Coupled fluid VTE*)
MomentumConservation[T_?VarQ,Veff_?VarQ,U_?VecVarQ]:=0;


(* ::Section::Initialization:: *)
(*Numerical Solver*)


(* ::Input::Initialization:: *)
ClearAll[GetBifluidSolve, GetVHESolve];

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

GetBifluidSolve[params_, emesh_, bcs_, sf_] :=
    (
        ClearAll[BifluidSolve];
        BifluidSolve[vars_, \[Delta]T_?NumericQ, \[Delta]V_?NumericQ] := NDSolveValue[
            {{(EnergyConservation @@ #1)[#2], (ChargeConservation @@ #1)[#2], (ElectronMomentumConservation
             @@ Append[#1,sf])[#2], (PhononMomentumConservation @@ Append[#1,sf])[#2]} == {0, 0, {0, 0},
             {0, 0}}, (bcs[##, \[Delta]T, \[Delta]V]& @@ #1)[#2]}&[vars, params], FlattenVars[
            vars], {x, y} \[Element] emesh, Method -> {"FiniteElement", "InterpolationOrder"
             -> InterpolationOrderHelper[vars], "IntegrationOrder" -> 5}];
    );

GetVHESolve[params_,emesh_,bcs_] :=
    (
        ClearAll[VHESolve];
        VHESolve[vars_, \[Delta]T_?NumericQ] := NDSolveValue[{{(EnergyConservation
             @@ #1)[#2], (PhononMomentumConservation @@ Append[#1,sf])[#2]} == {0, {0, 0}}, 
            (bcs[##, \[Delta]T]& @@ #1)[#2]}& @@ {vars, params}, FlattenVars[vars
            ], {x, y} \[Element] emesh, Method -> {"FiniteElement", "InterpolationOrder"
             -> InterpolationOrderHelper[vars], "IntegrationOrder" -> 5}];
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
