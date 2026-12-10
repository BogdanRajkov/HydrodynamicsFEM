# HydrodynamicsFEM

Finite-element solutions of the viscous thermoelectric equations (VTE) for coupled
electron–phonon hydrodynamics, with transport coefficients computed from first principles by
[Phoebe](https://github.com/phoebe-team/phoebe). The solver is written in Mathematica,
preprocessing and plotting are in Python.

This code was used to generate Figs. 4 and 5 in [arXiv:2503.07560](https://arxiv.org/abs/2503.07560), as well as Figs. 1 and 5 in [PRL 136, 186302](https://arxiv.org/abs/2303.12777).

## Pipeline

The code is split into three stages:

```
Phoebe JSON output
      │  convert_phoebe/   phoebe2csv.py: bulk and effective (finite-size corrected) coefficients
      ▼
runs/<run>/parameters/effective_coefficients.csv
      │  solve_vte/        Mathematica FEM solver + run scripts
      ▼
$DATA_DIR/<case>/{solutions,Q,J}.csv  ──csv2npy.py──▶  *.npy, linked from runs/<run>/results/
      │  plot_figures/     matplotlib figures
      ▼
figures
```

| Directory | Contents |
|---|---|
| `convert_phoebe/` | `phoebe2csv.py` (reads Phoebe JSON, writes CSV), `tensor.py`, `ballistic_corrections.py` |
| `solve_vte/` | `bifluid.wls`, `diffusive.wls`, `mixed.wls` (solvers), `VTE_package.wl` (equations), `geometry_*.wl` (geometries), `csv2npy.py`, `setup_run.sh`, `run.sh`, `parallel.sh` |
| `plot_figures/` | one module per geometry with its figures (`tunnel.py`, `star.py`, `bottle.py`), the shared `Geometry` interface and loader (`geometry.py`), and geometry-independent building blocks (`panels.py`, `postprocessing.py`, `streamlines.py`, `colorbar.py`) |
| `example/` | a complete example run directory (strongly electron-doped graphite) |
| `publication.mplstyle` | matplotlib style used by all figures |
| `runs/` | run directories (not tracked by git) |

Three kinds of solution can be computed:

- **bifluid**: separate electron and phonon drift velocities;
- **mixed**: a single fluid velocity;
- **diffusive**: no drift velocities (temperature and voltage only).

## Requirements

- Python ≥ 3.12 with numpy, scipy and matplotlib
- Mathematica, for the solver (tested with 14.2). The scripts call the `math -script` CLI

## Inputs

 Transport coefficients and bandstructures calculated by Phoebe, given as JSON files.

## Quick start: the example run

`example/` is a run directory for strongly electron-doped graphite at 70 K with the Phoebe output it was made from. The Phoebe JSON files are gzipped to keep
the repository small. Unzip them first:

```bash
cd example/parameters
gunzip -k *.json.gz
python ../../convert_phoebe/phoebe2csv.py convert.p2c    # remakes the coefficient CSVs
cd ../..
```

The resulting `bulk_coefficients.csv` and `effective_coefficients.csv` are already included,
so this step only needs to be repeated after changing the input. To solve and plot:

```bash
solve_vte/setup_run.sh example        # writes example/run.conf; keeps the included cases.txt
solve_vte/parallel.sh example         # solves the cases in example/cases.txt
```

The solutions are linked into `example/results/` (the raw output goes to
`${FEMDATA:-$HOME/FEMdata}/example`) and can be loaded with
`geometry.load_solution(postprocessing.solution_files("example", "bifluid", 0.1, -1, 0, 0), tunnel.Tunnel())`.
Only the inputs in `example/` are tracked by git; everything the run scripts write there is
ignored.

## Run directories

Each simulated system is a directory under `runs/`; directories can be grouped
(e.g. `runs/graphite/strongElDoped`). A run directory contains:

| Path | Contents |
|---|---|
| `parameters/` | `effective_coefficients.csv` (what the solver reads), `bulk_coefficients.csv`, and optionally the Phoebe JSON files and the `convert.p2c` used to make them |
| `run.conf` | run settings written by `setup_run.sh`: `RUN_NAME`, `DATA_DIR`, `GEOMETRY`, `SLIP_FACTOR` |
| `cases.txt` | list of cases for `parallel.sh` |
| `<case>/` | one directory per solved case: `out.log`, csv2npy logs and `run_info.txt` (arguments, date, host and the git commit of the solver) |
| `results/` | symlinks to the converted `.npy` solutions, read by the plotting code |

The raw solver output is large (hundreds of MB per case), so it is written outside the
repository, to `DATA_DIR`. By default this is `${FEMDATA:-$HOME/FEMdata}/<path of the run
under runs/>`; set `FEMDATA`, or pass `--data-dir` to `setup_run.sh`, to put it elsewhere.

## Usage

### 1. Make the coefficients

Write a `.p2c` input file next to the Phoebe JSON files (see
`example/parameters/convert.p2c`) and run, from that directory,

```bash
python <repo>/convert_phoebe/phoebe2csv.py convert.p2c
```

This writes `bulk_coefficients.csv` and `effective_coefficients.csv` (the bulk coefficients
combined with ballistic corrections for the given `sample_size`). `prefix` is prepended to all
file names and to `outdir`. Keys: the five JSON files, `outdir`, `sample_size` (value and
unit), `is_dense`, `dimension`, `isotropic` and `momentum`. Both older and newer Phoebe
output can be read: the momentum contributions (`momentumSeebeck`,
`momentumElectricalConductivity`) moved from the transport to the real-space coefficients
file between Phoebe versions, and the converter looks in both.

### 2. Set up a run

```bash
mkdir -p runs/myrun/parameters
cp effective_coefficients.csv runs/myrun/parameters/
solve_vte/setup_run.sh runs/myrun [--geometry tunnel|star|bottle] [--slip-factor X] [--data-dir DIR]
```

`setup_run.sh` is safe to repeat: it never touches existing cases, results or data, and keeps
`run.conf` and `cases.txt` unless given `-f`.

- `--geometry` chooses `solve_vte/geometry_<name>.wl`; the default is `tunnel`
  (a tunnel opening into a circular chamber). `bottle` (a rectangle narrowing into a neck) is
  only supported by the diffusive solver.
- `--slip-factor` multiplies the slip part of the viscosity within `viscBound` (0.1 μm) of
  the walls; the default is 0.001, and 1 means no slip layer.

### 3. Solve

One case:

```bash
solve_vte/run.sh runs/myrun bifluid   <dT> <dV> <Ue0> <Up0>
solve_vte/run.sh runs/myrun diffusive <dT> <dV>
solve_vte/run.sh runs/myrun mixed     <dT> <dV> <U0>
```

`dT` is in K and `dV` in mV; `Ue0`, `Up0` and `U0` are velocity boundary conditions.
`run.sh` solves the case, converts the output to `.npy` with `csv2npy.py` and links it into
`results/`. A case whose directory already exists is skipped.

Several cases in parallel: list them in `runs/myrun/cases.txt`, one per line,

```
bifluid   0.1 -1 0 0
diffusive 0.1 -1
```

and run `solve_vte/parallel.sh runs/myrun`.

A diffusive case takes under a minute; a bifluid case takes several minutes to solve and
longer to convert to `.npy`.

The solver scripts can also be called directly, e.g.
`math -script solve_vte/bifluid.wls <run_dir> <results_dir> <dT> <dV> <Ue0> <Up0> [geometry [slip_factor]]`.

### 4. Plot

Each geometry has its own module in `plot_figures/`, with a `Geometry` class and the figures for
that geometry:

| Module | Geometry | Figures |
|---|---|---|
| `tunnel.py` | `Tunnel(a, b, R, d)`: tunnel opening into a circular chamber | device grids (VTE vs DTE, convergence test, ...), inversion and line plots |
| `star.py` | `Star(dims)`: fluid-mixing device | `figure_7` (Fig. 7 of the paper) |
| `bottle.py` | `Bottle(l1, l2, w1, w2)`: rectangle with a neck | `sf2` (Supplementary Fig. 2 of the VHE paper, from VHE solution files) |

A geometry describes its shape (`mask`, `extent`), how its solutions are loaded, and how its
panels are drawn (`streamplot`, `format_axes`, scale bar, boundary-condition labels). The
geometry-independent code (`panels.py`: colour scales, density plots, heat/charge panels,
`device_grid`; `streamlines.py`; `postprocessing.py`) uses only those methods.

Solutions are found with `postprocessing.solution_files(run_dir, kind, dT, dV, ...)` and loaded
with `geometry.load_solution(files, geometry)`, the same loader for every geometry. Loaded data is
in the geometry's plotting frame; for the tunnel that is the solver's frame shifted by +a, so the
tunnel spans 0 <= x <= 2a.

```bash
.venv/bin/python plot_figures/tunnel.py                  # figure selected in its __main__ block
.venv/bin/python plot_figures/star.py runs/star/351xk-27xq
.venv/bin/python plot_figures/bottle.py <VHE sf2_data directory>
```

The style file is found relative to the scripts; output files are written to the working
directory.
