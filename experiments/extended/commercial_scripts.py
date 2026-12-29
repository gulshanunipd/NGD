"""Writes the CST macros and HFSS scripts in commercial_check/ from the final design dimensions."""
import json
from gengnd.config import ROOT
from gengnd.geometry.cells import build
OUT = ROOT / "commercial_check"
F0 = dict(fr4_2p6ghz=2.6, fr4_3ghz=3.0, fr4_3p5ghz=3.5)
P, H, T, AIR, EPS, TAND, SIG, EDGE = 12.0, 1.6, .035, 20.0, 4.2, .02, 5.8e7, .1
u = lambda v: f"{v:.6f}".rstrip("0").rstrip(".") if abs(v) > 5e-7 else "0"


def cst(n, f0, rects):
    steps = []
    add = lambda title, body, optional=False: steps.append((title, body.strip("\n").split("\n"), optional))
    add("units and frequency", f'''
With Units
     .Geometry "mm"
     .Frequency "GHz"
     .Time "ns"
End With
Solver.FrequencyRange "2", "4"''')
    add("background and boundaries", f'''
With Background
     .ResetBackground
     .XminSpace "0.0"
     .XmaxSpace "0.0"
     .YminSpace "0.0"
     .YmaxSpace "0.0"
     .ZminSpace "{u(AIR)}"
     .ZmaxSpace "{u(AIR)}"
     .ApplyInAllDirections "False"
End With
With Boundary
     .Xmin "unit cell"
     .Xmax "unit cell"
     .Ymin "unit cell"
     .Ymax "unit cell"
     .Zmin "expanded open"
     .Zmax "expanded open"
     .Xsymmetry "none"
     .Ysymmetry "none"
     .Zsymmetry "none"
     .XPeriodicShift "0.0"
     .YPeriodicShift "0.0"
     .ZPeriodicShift "0.0"
     .PeriodicUseConstantAngles "False"
     .SetPeriodicBoundaryAngles "0.0", "0.0"
     .SetPeriodicBoundaryAnglesDirection "outward"
     .UnitCellFitToBoundingBox "True"
     .UnitCellDs1 "0.0"
     .UnitCellDs2 "0.0"
     .UnitCellAngle "90.0"
End With''')
    add("material FR4 of the paper", f'''
With Material
     .Reset
     .Name "FR4_paper"
     .FrqType "all"
     .Type "Normal"
     .SetMaterialUnit "GHz", "mm"
     .Epsilon "{EPS}"
     .Mue "1.0"
     .Kappa "0.0"
     .TanD "{TAND}"
     .TanDFreq "{f0}"
     .TanDGiven "True"
     .TanDModel "ConstTanD"
     .Colour "0.94", "0.82", "0.76"
     .Create
End With''')
    add("material copper of the paper", f'''
With Material
     .Reset
     .Name "Copper_paper"
     .FrqType "all"
     .Type "Lossy metal"
     .SetMaterialUnit "GHz", "mm"
     .Mue "1.0"
     .Kappa "{SIG:.1e}"
     .Colour "1", "0.6", "0.1"
     .Create
End With''')
    brick = lambda name, mat, x0, x1, y0, y1, z0, z1: f'''With Brick
     .Reset
     .Name "{name}"
     .Component "cell"
     .Material "{mat}"
     .Xrange "{u(x0)}", "{u(x1)}"
     .Yrange "{u(y0)}", "{u(y1)}"
     .Zrange "{u(z0)}", "{u(z1)}"
     .Create
End With'''
    add("substrate", brick("substrate", "FR4_paper", -P/2, P/2, -P/2, P/2, -H, 0))
    for ring, rs in (("outer", rects[:5]), ("inner", rects[5:])):
        add(f"{ring} ring", "\n".join([brick(ring if i == 0 else f"{ring}_{i}", "Copper_paper", a, c, b, d, 0, T) for i, (a, b, c, d) in enumerate(rs)]
                                      + [f'Solid.Add "cell:{ring}", "cell:{ring}_{i}"' for i in range(1, 5)]))
    add("Floquet ports", f'''
With FloquetPort
     .Reset
     .SetDialogTheta "0"
     .SetDialogPhi "0"
     .SetSortCode "+beta/pw"
     .SetCustomizedListFlag "False"
     .Port "Zmin"
     .SetNumberOfModesConsidered "2"
     .SetDistanceToReferencePlane "{u(-AIR)}"
     .SetUseCircularPolarization "False"
     .Port "Zmax"
     .SetNumberOfModesConsidered "2"
     .SetDistanceToReferencePlane "{u(-AIR - T)}"
     .SetUseCircularPolarization "False"
End With''')
    add("frequency domain solver", f'''
ChangeSolverType "HF Frequency Domain"
Mesh.SetCreator "High Frequency"
With FDSolver
     .Reset
     .SetMethod "Tetrahedral", "General purpose"
     .OrderTet "Second"
     .Stimulation "All", "All"
     .ResetExcitationList
     .AutoNormImpedance "False"
     .ModesOnly "False"
     .AccuracyTet "1e-6"
     .MeshAdaptionTet "True"
     .RemoveAllStopCriteria "Tet"
     .AddStopCriterion "All S-Parameters", "0.001", "2", "Tet", "True"
     .SetNumberOfResultDataSamples "4001"
     .AccuracyROM "1e-5"
     .AddSampleInterval "{f0}", "{f0}", "1", "Single", "True"
     .AddSampleInterval "{f0 - .06:.3f}", "{f0 + .06:.3f}", "25", "Equidistant", "False"
     .AddSampleInterval "", "", "", "Automatic", "False"
End With''')
    add("mesh refinement passes", '''
With MeshAdaption3D
     .SetType "HighFrequencyTet"
     .MinPasses "6"
     .MaxPasses "15"
     .MaxDeltaS "0.005"
End With''', True)
    for ring in ("outer", "inner"):
        add(f"fine mesh on the {ring} ring", f'''
With MeshSettings
     With .ItemMeshSettings ("solid$cell:{ring}")
          .SetMeshType "Tet"
          .Set "Size", "{EDGE}"
     End With
End With''', True)
    L = [f"' GenNGD final design {n}: periodic cell for CST Studio Suite (high-frequency / Microwave Studio project)",
         "' Start from an empty, SAVED project, open this file in the VBA macro editor and press Run (F5).",
         f"' Lengths in mm. Copper on the +z side. Slab from z = -{H} to 0. Electric field along y.",
         "' S-parameters are referred to z = 0 (port Zmax) and to the back of the slab (port Zmin).",
         "Option Explicit", "", "Dim skipped As String", "", "Sub Main ()", "     Dim s As String", '     skipped = ""', ""]
    q = lambda x: x.replace('"', '""')
    for title, body, opt in steps:
        L += ['     s = ""'] + [f'     s = s + "{q(b)}" + vbLf' for b in body]
        L += [f'     {"TryStep" if opt else "AddToHistory"} "GenNGD: {title}", s', ""]
    L += ['     If skipped <> "" Then MsgBox "These settings were not accepted by this version; please set them by hand (see README):" + vbLf + skipped', "",
          '     If MsgBox("Model built. Check it on screen. Start the solver now?", vbYesNo) = vbYes Then',
          "          FDSolver.Start", "          ExportResult", "     End If", "End Sub", "",
          "Sub TryStep (title As String, s As String)", "     On Error GoTo Failed", "     AddToHistory title, s", "     Exit Sub", "Failed:", "     skipped = skipped + title + vbLf", "End Sub", "",
          "Sub ExportResult ()", "     ' No renormalisation: the ports keep the impedance of free space.", "     With TOUCHSTONE", "          .Reset",
          f'          .FileName GetProjectPath("Root") + "\\{n}_cst"', '          .Impedance "377"', '          .Format "RI"', '          .FrequencyRange "Full"',
          '          .Renormalize "False"', '          .UseARResults "False"', '          .SetNSamples "4001"', "          .Write", "     End With",
          f'     MsgBox "Touchstone file written next to the project: {n}_cst"', "End Sub", ""]
    return "\r\n".join(L)


HFSS = '''# -*- coding: utf-8 -*-
# GenNGD final design @N@: periodic cell for Ansys HFSS (Electronics Desktop).
# Tools > Run Script, then choose this file.  It makes a new project; solving starts only if SOLVE is True.
# Lengths in mm. Copper on the +z side. Slab from z = -1.6 to 0. Electric field along y.
# S-parameters are referred to z = 0 (port Front) and to the back of the slab (port Back).
import os
import ScriptEnv

SOLVE = True                               # False: only build the model
OUT = os.path.join(os.path.expanduser("~"), "GenNGD_HFSS")   # project and Touchstone files go here

NAME = "@N@"
F0 = @F0@                                   # GHz
P, H, T, AIR = @P@, @H@, @T@, @AIR@              # period, slab, copper, air above and below
EPS, TAND, SIGMA = @EPS@, @TAND@, @SIG@
EDGE = @EDGE@                                 # largest element edge on the copper
OUTER = @OUTER@
INNER = @INNER@                             # rectangles: x0, y0, x1, y1

ScriptEnv.Initialize("Ansoft.ElectronicsDesktop")
oDesktop.RestoreWindow()
if not os.path.isdir(OUT):
    os.makedirs(OUT)


def mm(v):
    return "%.6fmm" % v


def log(text):
    oDesktop.AddMessage("", "", 0, "GenNGD: " + text)


oProject = oDesktop.NewProject()
try:
    oProject.InsertDesign("HFSS", NAME, "DrivenModal", "")
except Exception:
    oProject.InsertDesign("HFSS", NAME, "HFSS Modal Network", "")
oDesign = oProject.SetActiveDesign(NAME)
oEditor = oDesign.SetActiveEditor("3D Modeler")
oEditor.SetModelUnits(["NAME:Units Parameter", "Units:=", "mm", "Rescale:=", False])
oDefs = oProject.GetDefinitionManager()
oDefs.AddMaterial(["NAME:FR4_paper", "CoordinateSystemType:=", "Cartesian", "BulkOrSurfaceType:=", 1,
                   ["NAME:PhysicsTypes", "set:=", ["Electromagnetic"]],
                   "permittivity:=", str(EPS), "dielectric_loss_tangent:=", str(TAND)])
oDefs.AddMaterial(["NAME:Copper_paper", "CoordinateSystemType:=", "Cartesian", "BulkOrSurfaceType:=", 1,
                   ["NAME:PhysicsTypes", "set:=", ["Electromagnetic"]],
                   "permeability:=", "1", "conductivity:=", "%.0f" % SIGMA])


def box(name, material, x0, y0, z0, x1, y1, z1, color, transparency, inside):
    oEditor.CreateBox(["NAME:BoxParameters", "XPosition:=", mm(x0), "YPosition:=", mm(y0), "ZPosition:=", mm(z0),
                       "XSize:=", mm(x1 - x0), "YSize:=", mm(y1 - y0), "ZSize:=", mm(z1 - z0)],
                      ["NAME:Attributes", "Name:=", name, "Flags:=", "", "Color:=", color,
                       "Transparency:=", transparency, "PartCoordinateSystem:=", "Global", "UDMId:=", "",
                       "MaterialValue:=", '"%s"' % material, "SurfaceMaterialValue:=", '""', "SolveInside:=", inside])


Z0, Z1 = -H - AIR, T + AIR
box("air", "vacuum", -P / 2, -P / 2, Z0, P / 2, P / 2, Z1, "(200 220 255)", 0.95, True)
box("substrate", "FR4_paper", -P / 2, -P / 2, -H, P / 2, P / 2, 0.0, "(120 170 90)", 0.4, True)
for ring, rects in (("outer", OUTER), ("inner", INNER)):
    parts = []
    for i, (x0, y0, x1, y1) in enumerate(rects):
        parts.append(ring if i == 0 else "%s_%d" % (ring, i))
        box(parts[-1], "Copper_paper", x0, y0, 0.0, x1, y1, T, "(220 130 40)", 0.0, False)
    oEditor.Unite(["NAME:Selections", "Selections:=", ",".join(parts)],
                  ["NAME:UniteParameters", "KeepOriginals:=", False])


def face(x, y, z):
    return int(oEditor.GetFaceByPosition(["NAME:Parameters", "BodyName:=", "air", "XPosition:=", mm(x),
                                          "YPosition:=", mm(y), "ZPosition:=", mm(z)]))


oModule = oDesign.GetModule("BoundarySetup")
ZM = Z1 - AIR / 2


def periodic(tag, f1, f2, o1, u1, o2, u2, flip):
    """Periodic pair.  Newer releases have a one-step command; older ones need two."""
    scan = ["PhaseDelay:=", "UseScanAngle", "Phi:=", "0deg", "Theta:=", "0deg"]
    try:
        oModule.AssignLatticePair(["NAME:Pair" + tag, "Faces:=", [f1, f2], "ReverseV:=", False] + scan)
        return
    except Exception:
        pass
    v = lambda o, p: ["NAME:CoordSysVector", "Coordinate System:=", "Global", "Origin:=", [mm(q) for q in o], "UPos:=", [mm(q) for q in p]]
    try:
        oModule.AssignPrimary(["NAME:First" + tag, "Faces:=", [f1], v(o1, u1), "ReverseV:=", flip])
        oModule.AssignSecondary(["NAME:Second" + tag, "Faces:=", [f2], v(o2, u2), "ReverseV:=", not flip,
                                 "Primary:=", "First" + tag] + scan)
    except Exception:
        oModule.AssignMaster(["NAME:First" + tag, "Faces:=", [f1], v(o1, u1), "ReverseV:=", flip])
        oModule.AssignSlave(["NAME:Second" + tag, "Faces:=", [f2], v(o2, u2), "ReverseV:=", not flip,
                             "Master:=", "First" + tag, "UseScanAngles:=", True, "Phi:=", "0deg", "Theta:=", "0deg"])


a = P / 2
periodic("X", face(-a, 0, ZM), face(a, 0, ZM), (-a, -a, Z0), (-a, a, Z0), (a, -a, Z0), (a, a, Z0), False)
periodic("Y", face(0, -a, ZM), face(0, a, ZM), (-a, -a, Z0), (a, -a, Z0), (-a, a, Z0), (a, a, Z0), True)


def port(name, z, depth):
    modes, table = ["NAME:Modes"], ["NAME:ModesList"]
    for i, pol in enumerate(("TE", "TM")):
        modes.append(["NAME:Mode%d" % (i + 1), "ModeNum:=", i + 1, "UseIntLine:=", False, "CharImp:=", "Zpi"])
        table.append(["NAME:Mode", "ModeNumber:=", i + 1, "IndexM:=", 0, "IndexN:=", 0, "KC2:=", 0,
                      "PropagationState:=", "Propagating", "Attenuation:=", 0, "PolarizationState:=", pol,
                      "AffectsRefinement:=", True])
    o = [mm(-a), mm(-a), mm(z)]
    oModule.AssignFloquetPort(
        ["NAME:" + name, "Faces:=", [face(0, 0, z)], "NumModes:=", 2, "DoDeembed:=", True, "DeembedDist:=", mm(depth),
         "RenormalizeAllTerminals:=", False, modes, "ShowReporterFilter:=", False, "ReporterFilter:=", [False, False],
         "UseScanAngles:=", True, "Phi:=", "0deg", "Theta:=", "0deg",
         ["NAME:LatticeAVector", "Coordinate System:=", "Global", "Start:=", o, "End:=", [mm(a), mm(-a), mm(z)]],
         ["NAME:LatticeBVector", "Coordinate System:=", "Global", "Start:=", o, "End:=", [mm(-a), mm(a), mm(z)]], table])


port("Front", Z1, AIR + T)                  # wave arrives from here; reference plane at z = 0
port("Back", Z0, AIR)                       # reference plane at the back of the slab

oDesign.GetModule("MeshSetup").AssignLengthOp(
    ["NAME:FineCopper", "RefineInside:=", False, "Enabled:=", True, "Objects:=", ["outer", "inner"],
     "RestrictElem:=", False, "NumMaxElem:=", "1000", "RestrictLength:=", True, "MaxLength:=", mm(EDGE)])

oAnalysis = oDesign.GetModule("AnalysisSetup")
oAnalysis.InsertSetup("HfssDriven",
    ["NAME:Setup1", "Frequency:=", "%gGHz" % F0, "MaxDeltaS:=", 0.005, "PortsOnly:=", False, "UseMatrixConv:=", False,
     "MaximumPasses:=", 18, "MinimumPasses:=", 6, "MinimumConvergedPasses:=", 2, "PercentRefinement:=", 30,
     "IsEnabled:=", True, "BasisOrder:=", 1, "DoLambdaRefine:=", True, "DoMaterialLambda:=", True,
     "SetLambdaTarget:=", False, "Target:=", 0.3333, "UseMaxTetIncrease:=", False])


def sweep(name, kind, start, stop, step, extra):
    oAnalysis.InsertFrequencySweep("Setup1",
        ["NAME:" + name, "IsEnabled:=", True, "RangeType:=", "LinearStep", "RangeStart:=", "%.4fGHz" % start,
         "RangeEnd:=", "%.4fGHz" % stop, "RangeStep:=", "%gMHz" % step, "Type:=", kind,
         "SaveFields:=", False, "SaveRadFields:=", False] + extra)


sweep("Wide", "Interpolating", 2.0, 4.0, 0.5,
      ["InterpTolerance:=", 0.1, "InterpMaxSolns:=", 250, "InterpMinSolns:=", 0, "InterpMinSubranges:=", 1,
       "InterpUseS:=", True, "InterpUsePortImped:=", False, "InterpUsePropConst:=", True,
       "UseDerivativeConvergence:=", False, "UseFullBasis:=", True])
sweep("Near", "Discrete", F0 - 0.04, F0 + 0.04, 1.0, [])    # every point solved: checks the interpolated sweep

oProject.SaveAs(os.path.join(OUT, NAME + ".aedt"), True)
log("model built and saved in " + OUT)
if SOLVE:
    oDesign.Analyze("Setup1")
    oProject.Save()
    oSolutions = oDesign.GetModule("Solutions")
    for s in ("Wide", "Near"):
        path = os.path.join(OUT, "%s_hfss_%s.s4p" % (NAME, s.lower()))
        # format 3 = Touchstone; no renormalisation, so the ports keep the impedance of free space
        oSolutions.ExportNetworkData("", ["Setup1:" + s], 3, path, ["All"], False, 377, "S", -1, 1, 15)
        log("wrote " + path)
'''


def hfss(n, f0, rects):
    lst = lambda rs: "[" + ",\n         ".join("(" + ", ".join(u(v) for v in r) + ")" for r in rs) + "]"
    t = HFSS
    for k, v in dict(N=n, F0=f0, P=P, H=H, T=T, AIR=AIR, EPS=EPS, TAND=TAND, SIG=SIG, EDGE=EDGE, OUTER=lst(rects[:5]), INNER=lst(rects[5:])).items():
        t = t.replace(f"@{k}@", str(v))
    return t


if __name__ == "__main__":
    d = json.loads((ROOT / "results/extended/final_designs.json").read_text())
    for n, f0 in F0.items():
        r = build("nested_srr", d[n]["params_mm"]).rects
        (OUT / f"cst/{n}.bas").write_text(cst(n, f0, r), newline="")
        (OUT / f"hfss/{n}.py").write_text(hfss(n, f0, r))
        print(n, "written")
