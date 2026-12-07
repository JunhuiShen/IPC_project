# 3D IPC — Incremental Potential Contact Simulation

A C++17 command-line simulator for cloth, deformable solids, rigid bodies, and
scenes that combine them. It uses Incremental Potential Contact (IPC) for mesh
collisions, with analytic signed-distance fields (SDFs) for prescribed obstacles.
The simulator exports mesh sequences and restart checkpoints for viewing and
further processing; it does not open a viewer.

## Contents

- [Mathematical verification in Lean](#mathematical-verification-in-lean)
- [Getting started](#getting-started)
- [Components and versions](#components-and-versions)
- [Built-in scenes](#built-in-scenes)
- [Common settings](#common-settings)
- [Output and restart](#output-and-restart)
- [Example scene commands](#example-scene-commands)
- [DAT scene commands](#dat-scene-commands)
- [Build and test](#build-and-test)
  - [CCD testing data](#ccd-testing-data)
- [Troubleshooting](#troubleshooting)
- [Source guide](#source-guide)
- [Acknowledgments](#acknowledgments)

## Mathematical verification in Lean

Core lemmas and theorems, including the collision-free invariant, completeness of
pair registration, and safety of contact culling, are formalized and checked in
[Lean 4](lean_proof_check/README.md) under their stated mathematical assumptions.

## Getting started

### Requirements

- A C++17 compiler and CMake 3.24+.
- OpenMP. On macOS with AppleClang, CMake looks for Homebrew `libomp`.
- Boost **1.70 or newer** with its CMake package configuration.
- Git and network access for the first configuration. CMake fetches Eigen
  3.4.0 and Tight-Inclusion CCD 1.0.6, plus their configured dependencies.
- GoogleTest when building tests. It is optional for the simulator-only build
  below.

### Build and run a small scene

All commands in this README use 64 OpenMP threads. From the repository root,
configure the build directory before building:

```sh
cd 3D_IPC
export OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE
export OMP_PROC_BIND=spread OMP_PLACES=cores
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=OFF -DIPC_BUILD_TOOLS=OFF
cmake --build build --target 3D_sim -j 64
```

**All remaining commands run from `3D_IPC/`.** Start with a 100-vertex cloth:

```sh
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim \
  --example 1 --twist_nx 9 --twist_ny 9 \
  --fps 30 --num_frames 30 --substeps 3 \
  --max_substep_iters 3 --fixed_iters --node_box_update_count 3 \
  --use_simd true \
  --format geo --outdir twisting_cloth_output
```

This simulates one second and writes `frame_0000.geo` through `frame_0030.geo`,
plus matching `state_NNNN.bin` checkpoints. Frame 0 is the initial state. Load
the numbered GEO files as a sequence in Houdini. The scene commands below
provide longer, larger runs.

A fresh run replaces the existing `--outdir` folder. Use a dedicated results
folder and a different path for each run you want to keep.

To see every option and its base default:

```sh
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --help
```

Scene presets in `ipc_args.h` can override these base defaults; explicitly
supplied flags take precedence over those presets. Some scene builders also
adjust contact distances or disable inapplicable features.

### Build options

Release builds enable interprocedural optimization when supported; use
`-DIPC_ENABLE_IPO=OFF` to disable it. On x86 GCC/Clang builds,
`IPC_ENABLE_NATIVE_ARCH=ON` enables the build machine's CPU instructions.
Use `-DIPC_ENABLE_NATIVE_ARCH=OFF` when building for another CPU. SIMD assembly
uses the available backend or a scalar fallback; OpenMP controls parallel
threads independently.

The GPU driver in [`gpu/`](gpu/) provides three solvers:

- **Reference DAT** (`--solver dat-reference`): Newton's original solver and
  energies on the shared twisting-cloth example.
- **DAT with our energies** (`--solver dat`): the same DAT algorithm with our
  material and IPC/friction energies, for cloth and deformable solids.
- **Our Gauss–Seidel solver** (`--solver ipc`, the default): our local updates
  and CCD, for cloth, solids, rigid bodies and mixed scenes.

All three use Newton/Warp GPU infrastructure. See the [GPU guide](gpu/README.md)
for their differences, source files, build instructions and run commands.

### Components and versions

We use the following environment for the CPU simulator:

| Component | Version / configuration |
|---|---|
| C++ standard | C++17. |
| Compiler | GCC/G++ **11.4.0**. |
| CMake | **3.22.1** with populated dependency sources. |
| CMake project | Root [CMakeLists.txt](CMakeLists.txt). |
| Build generator | Ninja **1.10.1**. |
| Boost headers | **1.83.0**, `BOOST_VERSION=108300`; header-only `Boost::headers`. |
| Eigen | **3.4.0** headers. |
| Tight-Inclusion CCD | **v1.0.6**, commit `7377d78162f9fdb5fe44b54b6f9c01bc6ce0885a`; double precision enabled. |
| spdlog | **1.11.0**, commit `ad0e89cbfb4d0c1ce4d097e134eb7be67baebb36`; static library. |
| OpenMP | OpenMP **4.5**, GCC `-fopenmp`; GNU `libgomp1` package `12.3.0-1ubuntu1~22.04.3`. |
| C++ runtime | `libstdc++6` package `12.3.0-1ubuntu1~22.04.3`. |
| C runtime | glibc package `2.35-0ubuntu3.15`. |
| CPU | AMD EPYC 9554P; 64 physical cores / 128 logical CPUs. |
| Simulation workers | 64 OpenMP workers, one per physical core; `OMP_DYNAMIC=FALSE`, `OMP_WAIT_POLICY=ACTIVE`, `OMP_PROC_BIND=spread`, `OMP_PLACES=cores`. |

The CPU Release configuration enables `IPC_BUILD_SIMULATOR=ON`,
`IPC_ENABLE_IPO=ON`, and `IPC_ENABLE_NATIVE_ARCH=ON`, with
`BUILD_TESTING=OFF` and `IPC_BUILD_TOOLS=OFF` for simulator-only builds.
The simulator uses `-O3 -DNDEBUG -flto -fno-fat-lto-objects -march=native
-fopenmp`; internal static libraries also use `-fPIC`. The root CMake file
applies `-ffp-contract=off -fno-math-errno` to the volumetric polar-decomposition
sources, with `-fno-lto` on those sources under GCC.

## Built-in scenes

Select a scene with `--example N`; IDs run consecutively from 1 to 22.
Categories describe the simulated material models: **cloth** uses shell
meshes, **rigid body** uses rigid motion, and **solid** uses deformable
tetrahedral meshes. **Mixed** scenes below contain cloth, rigid bodies, and
solids together. Prescribed/SDF obstacles do not change a cloth-only category.
There is no solid-only scene among the categorized examples.

| ID | Category | Scene |
|---|---|---|
| 1 | Cloth only | Square cloth clamped on two edges and twisted; the default scene. |
| 2 | Cloth only | Four cloth strips wrapped around two cylinders that twist and untwist. |
| 3 | Cloth only | Cloth wrapped around one cylinder that twists and untwists. |
| 4 | Cloth only | Dress loaded from an external data directory above an SDF ground plane; avatar loading is currently disabled. |
| 5 | Rigid body only | Freely rotating rigid tennis racket without gravity. |
| 6 | Rigid body only | Freely rotating space tool demonstrating the Dzhanibekov effect. |
| 7 | Rigid body only | Ten rigid hexagonal prisms stacked above a ground plane. |
| 8 | Mixed | Two Bunny/Spot solid, rigid cube, and rigid gear cycles stacked above pinned cloth. |
| 9 | Rigid body only | A dynamic threaded bolt falling through a nut with fixed position and orientation. |
| 10 | Mixed | Four horizontal layers of side-lying Bunny/Spot solids, rigid cubes, and rigid gears dropping onto pinned cloth. |
| 11 | Cloth only | A pinned cloth roll unrolling down an SDF ramp onto the ground. |
| 12 | Cloth only | Three cloth layers with one fixed edge and one oscillating edge. |
| 13 | Rigid body only | A frictionless linked wrecking ball smashing a wall of 560 rigid cubes. |
| 14 | Cloth only | Fifty free cloth sheets falling over an off-center fixed cylinder toward the ground. |
| 15 | Cloth only | Two hundred 141 × 141 free cloth sheets over an off-center cylinder; 3,976,200 vertices. |
| 16 | Rigid body only | Gears, cubes, balls and polygonal prisms drop onto an interlocking net built from the wrecking-ball chain-link mesh, with fixed boundary links. |
| 17 | Rigid body only | 300 mixed rigid objects (50 each of cubes, polygonal prisms, chain links, Bunny, Spot and gears) drop into one fixed open-top rigid box. |
| 18 | Rigid body only | Bike-chain assembly with 138 separate rigid bodies and 47,761 vertices, driven by moving spring pins on the large sprocket; both sprocket centers are fixed by default and gravity is disabled. Optional tensioning allows the large sprocket to translate. |
| 19 | Rigid body only | A world-X spool motor winds free chain links and lifts a rigid anchor. |
| 20 | Rigid body only | Free rigid stones settle into a standing arch under gravity with friction. |
| 21 | Rigid body only | A driven crank turns a hyperboloid gear pair on a fixed stand; tooth contact drives the second gear. |
| 22 | Rigid body only | One or more spring pins on G01 drive 28 gears mounted on 19 parallel shafts. The other wheels turn through tooth contact and shared shafts. |

### Scene assets

Examples 8–10, 13 and 16–22 use the supplied `example_obj/` assets. Paths below are
relative to **`3D_IPC/`**, so keep that working directory when running them.
See the [asset README](example_obj/README.md) for mesh credits and license references.

| Examples | Required files |
|---|---|
| 8, 10 | `example_obj/bunny_coarse/bunny_2000f.1.node` and `.ele`; `example_obj/spot/spot_2000f.1.node` and `.ele`; `example_obj/gear_z18_coarse.obj`. |
| 9 | `example_obj/bolt_and_nut/bolt_coarse_bolt.obj` and `bolt_coarse_nut.obj`. |
| 13 | `example_obj/wrecking_ball/link.obj` and `ball.obj`; `--datadir` can point to `example_obj` or its `wrecking_ball` folder. |
| 16 | `example_obj/wrecking_ball/link_32.obj` and `example_obj/gear_z18_180.obj`; cubes, plain spheres and polygonal prisms are generated procedurally. The optional single-ball mode needs only the link asset. |
| 17 | `example_obj/wrecking_ball/link_128.obj`, `example_obj/bunny_coarse/bunny_1000f.obj`, `example_obj/spot/spot_500f.obj` and `example_obj/gear_z18_coarse.obj`; cubes, prisms and the container are procedural. `--datadir` may point to an alternative `example_obj` root with these relative paths. |
| 18 | `example_obj/bike_chain/initial_bodies.txt` and the original `link.obj`, `barring.obj`, `pin.obj`, `sprocket-20teeth.obj` and `sprocket-8teeth.obj` in the same folder. `--datadir` may point to `example_obj` or its `bike_chain` folder. |
| 19 | `example_obj/anchor/anchor.obj`, `spool.obj` and `example_obj/wrecking_ball/link.obj`; `--datadir` accepts `example_obj` or its `anchor` folder. |
| 20 | `example_obj/arch/num_stones=101/stone-01.obj` through `stone-101.obj` and `example_obj/arch/plane.obj`; `--datadir` accepts `example_obj` or its `arch` folder. |
| 21 | `example_obj/hyperboloid_gears/out/gear1_crank.obj`, `gear2.obj`, and `stand.obj`; `--datadir` accepts `example_obj` or its `hyperboloid_gears` folder. |
| 22 | `example_obj/gear_system/meshes/` contains 28 full gear meshes. In `gear_system/simulation/`, `full_gears.txt` places each gear on its shaft and `shafts.txt` gives the 19 shaft centers, masses, and inertias. `--datadir` accepts `example_obj` or its `gear_system` folder. |

Example 4 needs a directory supplied with `--datadir`, containing
`dress_0000.obj`; the `body_0000.obj` loader is currently disabled. Other scenes
are generated procedurally.
Resolution flags are scene-specific: `twist_nx/ny` affect Example 1,
`osc_nx/nz` affect Example 12, and `drop_stack_count` plus `drop_cloth_nx/ny`
affect Examples 14 and 15. Example 14's default 50 sheets contain 245,000 cloth
vertices. Example 15 uses 4.2 m square sheets with 3 cm edges and 5 mm gaps,
`E=1e6`, `nu=0.25`, and `kB=0.001`. Its lowest sheet starts at 1.8 m, centered
at x=0.8 m; the cylinder has radius 0.55 m and center (-0.7, 0.65, 0) m.
For Example 15, explicit command-line settings override these presets. The staged
run below is being tested; full contact and spreading acceptance is pending.

## Common settings

Arguments use `--key value`. Boolean flags accept `true`/`false` or `1`/`0`;
a bare boolean flag enables it. Use the example commands below for
geometry-specific settings.
Scenes use meters and seconds, Young's moduli in pascals, densities in kg/m³,
and +y as the up direction.

| Setting | Meaning |
|---|---|
| `--num_frames N --fps F` | Simulated duration is `N/F` seconds; `fps` is output frequency, not measured solver speed. |
| `--substeps S` | Substep duration is `1/(fps × substeps)`. More substeps increase work per frame. |
| `--max_substep_iters K --fixed_iters` | Exactly K solver sweeps per substep. Without `fixed_iters`, residual tolerances allow early stopping. |
| `--node_box_update_count N` | Basic GS iterations between motion-box, collision-candidate, and color rebuilds. Setting N equal to `max_substep_iters` rebuilds once at the start of each substep. DAT/OGC use their checkpoint controls instead. |
| `--node_box_min --node_box_max` | Lower and upper bounds on motion-box half-extents. Vertex updates stay inside the current boxes until the next rebuild. |
| `--E --nu --density --thickness --kB` | Cloth material and bending properties; `kB=0` disables bending. |
| `--solid_E --solid_nu --solid_density` | Deformable-solid material properties, separate from cloth settings. |
| `--rigid_density` | Density for density-based rigid scenes; Examples 5–6 use calibrated masses. |
| `--bike_chain_tension_distance D --bike_chain_tension_duration T` | For the bike-chain example: move the large gear's finite spring targets by D metres in world +X over a smooth T-second ramp, then hold. The gear's COM remains a solved coordinate; D=0 retains fixed centers. |
| `--bike_chain_motor_ramp_duration T` | For the bike-chain example: start at rest and smoothly reach the requested motor speed over T seconds. The target angle integrates this speed ramp; T=0 retains immediate constant-speed startup. |
| `--d_hat --k_barrier` | Mesh contact activation distance and barrier stiffness. `d_hat=0` disables mesh barriers. |
| `--k_sdf --eps_sdf` | Prescribed-obstacle contact stiffness and soft contact range. |
| `--friction_coefficient` | Mesh/SDF Coulomb friction; zero disables it. `friction_velocity_epsilon` smooths near-zero slip. |
| `--exact_computation_fallback true` | Enable optimized exact CCD/contact calculations, matching barrier/friction handling, and colored-predictor path checks (default). Set `false` for the original non-exact mode. |
| `--ccd_exact_step_bound true` | Experimental direct exact separating-plane gap bound before legacy backtracking; rounded endpoint and path safety checks remain. Default `false`; requires exact fallback enabled and OGC disabled. |
| `--use_parallel true` | Parallel solver updates; set the thread count with `OMP_NUM_THREADS`. |
| `--verbose` | Print solver diagnostics. Fixed-iteration solves omit residual evaluation. |

### Solver selection

| Solver | Flags |
|---|---|
| Cloth | `_cloth` for shell-only scenes; `--use_simd false` selects scalar assembly (base default), and `--use_simd true` selects SIMD. |
| Rigid body | `_rb` for rigid-only scenes; uses the same scalar/SIMD setting. |
| General | `_general` for tetrahedral solids and mixed cloth/solid/rigid scenes; uses the same scalar/SIMD setting. |
| Basic cloth grid | `--use_cloth_grid true`; cloth only, with OGC disabled. See `--help` for grid sizing flags. |
| Planar DAT | `--use_dat true`; the native port for cloth, solid, rigid, and mixed scenes, including certified curved rigid trajectories. OGC and cloth grid must be disabled. Takes precedence over ordinary Gauss--Seidel solving. |
| Isotropic OGC | `--use_ogc true`; the dedicated native isotropic solver for cloth and solids. Select it separately from DAT and cloth grid. |
| Jacobi with level-based colored CCD | `--use_jacobi_level_based_ccd true`; CPU cloth/solid scenes without rigid bodies, with OGC and cloth grid disabled. Takes precedence over ordinary Gauss--Seidel solving; mutually exclusive with `--use_dat`. |
| CUDA solvers | Reference DAT, DAT with our energies, and our GS/CCD solver. See the [GPU guide](gpu/README.md#the-three-solvers) for selection and commands. |

The three ordinary Gauss--Seidel solvers are selected automatically from scene
geometry. Scene presets can enable SIMD assembly; `--use_simd` selects the
assembly backend directly. Per-vertex CCD uses the built-in linear kernels.
The global `--use_ccd_guess` initial guess uses Tight-Inclusion for simultaneous
vertex motion.

Run a small deformable example with DAT:

```sh
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 1 --twist_nx 9 --twist_ny 9 \
  --num_frames 1 --substeps 3 --max_substep_iters 20 --fixed_iters \
  --use_dat --dat_gamma 0.9 --format geo --outdir twisting_cloth_output
```

DAT and OGC use collision-detection checkpoints, a filtered inertial predictor,
and elasticity-only color sweeps; inertia targets and friction history stay
fixed. Both support fixed-iteration and residual-based stopping; see `--help`
for controls. The native APIs are `global_gauss_seidel_solver_dat` and
`global_gauss_seidel_solver_ogc` in `solver.h`/`solver.cpp`, based on
[Newton DAT](https://github.com/newton-physics/newton/blob/2134db9cd0354019061d36a2762f886d59e88306/newton/_src/solvers/vbd/particle_vbd_kernels.py),
[Gaia](https://github.com/AnkaChan/Gaia/blob/c229692045465a76233f9fba9197fb22bbfb3694/Simulator/Modules/VBDCloth/VBDClothPhysics.cpp)
and the [Divide and Truncate authors' project](https://ankachan.github.io/Projects/DAT/).
License notices are in [third_party/licenses](third_party/licenses).

Jacobi with level-based colored CCD uses fully frozen Jacobi proposals, with
force-residual convergence checks and a previous-position substep start. It
applies `collision_colored_ccd_initial_guess_level_based`
inside **every Jacobi iteration**: compute all proposed displacements from the
same frozen positions, then use level/color-ordered linear CCD to move toward
`current positions + proposed displacement`. Each filter call builds a new
collision schedule and performs its own discarded probe before its updating
sweeps. This is a separate solver, not a substep initial guess.

`--max_substep_iters` caps the outer Jacobi iterations.
`--colored_ccd_guess_iters` caps the inner CCD updating sweeps per Jacobi
iteration (default `10`), excluding the additional discarded probe. A cap of
`0` leaves the positions unchanged; the filter retains its existing early exits
when all targets are reached or a sweep makes no progress. The proposed
displacement already includes the solver's damping. It is not multiplied by
`--colored_ccd_guess_fraction`, and no DAT radius, padding, or gamma is used.
All external initial-guess flags are skipped. The CCD filter runs even when
`--use_ccd false`; it retains the existing linear CCD exact-fallback and
direct-step controls. Like DAT, it constrains mesh surface contact, not solid
element inversion or analytic SDF penetration; SDF penalties remain in the
Jacobi assembly.

Run a small deformable example with this solver:

```sh
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 1 --twist_nx 9 --twist_ny 9 \
  --num_frames 1 --substeps 3 --max_substep_iters 20 --fixed_iters \
  --use_jacobi_level_based_ccd --colored_ccd_guess_iters 1 \
  --format geo --outdir twisting_cloth_output
```

Two flags select the collision-colored initial guess for Gauss–Seidel.

- `--use_colored_ccd_guess true`: original color-ordered CCD sweeps of deformable vertices with rigid bodies held fixed.
- `--use_colored_ccd_guess_level_based true`: one discarded original-colored
  trial sweep builds fixed collision-graph levels, then actual updates restart
  at the current positions and proceed by level, then color.

In CPU rigid-only and mixed scenes the level-based predictor treats a rigid
body as one block. Its translation target is the previous center of mass plus
`colored_ccd_guess_fraction * dt * v_com`. The trial clips translation and then
rotation about the accepted center. The rotation target uses
`colored_ccd_guess_rotation_fraction * omega_n` over the same substep.
For each rigid body the score is the largest straight-line distance between
the starting and final world positions of any of its vertices in that trial.
A deformable vertex uses its own trial displacement. Within each connected
component of the contact graph, all blocks tied for the largest score seed
level 0. Graph distance from those seeds assigns the remaining levels.
The predictor discards the trial poses, runs the level-ordered translation
sweeps, then applies rotational CCD in level order at the accepted centers.
Set `--colored_ccd_guess_rotation_fraction` independently of the translation
fraction. It accepts values from 0 to 1 and defaults to 1. For example, 0.5
requests half of the predicted turn before CCD clipping. Zero skips rotation
in the guess. Each body's update mode determines which components can move.

To select the level-based predictor on the command line, pass
`--use_colored_ccd_guess false --use_colored_ccd_guess_level_based true`.
`--colored_ccd_guess_iters N` sets the maximum number of actual updating sweeps
for either method (default `10`). The level-based trial is additional and does
not count toward `N`; `N=0` skips both the trial and updates. Both methods stop
early if all nodes reach their targets or a complete sweep makes no progress.
`--colored_ccd_guess_fraction` scales the fixed predictor target displacement
`xhat - x^n` (default `1.0`, finite in `[0, 1]`); it leaves the solver's `xhat`
unchanged.
Both colored-guess modes are supported by the GPU solver.
Either colored guess overrides `--use_ccd_guess` and is ignored in OGC, DAT,
or the Jacobi CCD solver. `--use_ogc` selects the
dedicated cloth/solid solver; rigid and rigid/deformable mixed scenes are
rejected.
In [example.cpp](example.cpp), Example 12 caps `d_hat` at 2 mm (or 45% of the
nominal shortest edge, if smaller).

## Output and restart

`--outdir` chooses the results folder; `--format` accepts `geo` (default),
`obj`, `ply`, or `usd` (ASCII `.usda`). The default folder is `frames_sim3d/`.

| File | Contents |
|---|---|
| `frame_NNNN.*` | Simulated mesh at a completed frame; frame 0 is the initial state. |
| `state_NNNN.bin` | Particle and rigid-body state for restarting. |
| `static_colliders.*` | Prescribed obstacle geometry, when present. Load it alongside the simulated meshes. |
| `collider_NNNN.*` | Per-frame prescribed collider geometry for Examples 2–3. |

Houdini can use GEO output. OBJ and PLY provide mesh exports for other viewers.
`--write_substeps true` uses `frame_NNNN.*` for substep output instead of
completed-frame output and adds solver diagnostics. Leave it false for a normal
frame sequence. Checkpoints and collider exports still use frame numbers.

To continue the quick-start run from frame 30 through frame 60:

```sh
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim \
  --example 1 --twist_nx 9 --twist_ny 9 \
  --fps 30 --num_frames 60 --substeps 3 \
  --max_substep_iters 3 --fixed_iters --node_box_update_count 3 \
  --use_simd true \
  --format geo --outdir twisting_cloth_output --restart_frame 30
```

A restart preserves the folder and loads `state_0030.bin`. `num_frames` is the
final frame number, so this adds frames 31–60. Checkpoints store state, not run
settings: repeat the original scene, resolution, material, contact, and solver
options, including friction. Keep any required scene assets available.

The console reports mesh counts, solver iterations, and time per frame, then
total and average timing. Mixed solves with convergence checks also report
cloth, solid, and rigid residuals separately.

## Example scene commands

```bash
# Example 1: square cloth twisted in place, 240 frames at 0.5 turns/s
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 1 --fps 30 --exact_computation_fallback false --num_frames 240 \
  --E 115000 --nu 0.25 --kB 0.009 --kpin 1e9 --twist_rate 0.5 \
  --d_hat 0.005 --k_barrier 100 \
  --node_box_min 0.001 --node_box_max 0.01 \
  --fixed_iters --substeps 3 --max_substep_iters 3 --node_box_update_count 3 \
  --use_simd true --use_parallel true \
  --use_ccd_guess false --use_colored_ccd_guess false --use_colored_ccd_guess_level_based true \
  --colored_ccd_guess_iters 1 --colored_ccd_guess_fraction 0.97 \
  --outdir twisting_cloth_output --format geo

# Example 2: two cylinders, 2.0 turns, twist then untwist
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 2 --fps 30 --exact_computation_fallback false --num_frames 900 \
  --E 115000 --nu 0.25 --kB 0.009 --kpin 5e6 \
  --d_hat 0.005 --k_barrier 100 --k_sdf 1e5 --eps_sdf 0.002 \
  --node_box_min 0.00025 --node_box_max 0.01 --tcyl_max_turn 2.0 \
  --fixed_iters --substeps 4 --max_substep_iters 2 --node_box_update_count 2 \
  --use_simd true --use_parallel true \
  --use_ccd_guess false --use_colored_ccd_guess false --use_colored_ccd_guess_level_based true \
  --colored_ccd_guess_iters 2 --colored_ccd_guess_fraction 0.98 \
  --outdir two_cylinder_cloth_output --format geo

# Example 3: one yawing cylinder, 4.0 turns at 0.30 turns/s
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 3 --fps 30 --exact_computation_fallback false --num_frames 850 \
  --E 115000 --nu 0.25 --kB 0.009 --kpin 1e8 \
  --d_hat 0.005 --k_barrier 100 --k_sdf 1e9 --eps_sdf 0.002 \
  --node_box_min 0.00025 --node_box_max 0.01 \
  --tu_max_turn 4.0 --tu_twist_rate 0.30 \
  --fixed_iters --substeps 6 --max_substep_iters 3 --node_box_update_count 3 \
  --use_simd true --use_parallel true \
  --use_ccd_guess false --use_colored_ccd_guess false --use_colored_ccd_guess_level_based true \
  --colored_ccd_guess_iters 2 --colored_ccd_guess_fraction 0.99 \
  --outdir single_cylinder_cloth_output --format geo

# Example 4: dress loaded from a data directory above an SDF ground plane
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 4 --fps 30 --datadir /path/to/avatar_data \
  --use_simd true --format geo
```

Examples 5, 6, and 7 use the corresponding scene presets from `example.cpp`:

```bash
# Example 5: freely rotating tennis racket
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
 ./build/3D_sim --example 5 --fps 30 --num_frames 500 --substeps 30 --rigid_density 25 --tol_abs 1e-12 --tol_rel 1e-10 --outdir racket_output \
  --use_simd true --format geo

# Example 6: freely rotating space tool
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 6 --fps 30 --num_frames 2000 --substeps 30 --rigid_density 25 --tol_abs 1e-12 --tol_rel 1e-10 --outdir space_tool_output \
  --use_simd true --format geo

# Example 7: stationary stack of ten rigid polygons
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 7 --fps 30 --num_frames 100 --substeps 10 --d_hat 0.001 --eps_sdf 0.0002 --rigid_density 25 --gy 0 --outdir polygon_stack_output --format geo \
  --use_simd true

```

Examples 8–22 use the following scene commands:

```bash
# Example 8: Bunny/Spot solids with rigid cubes and gears
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
 ./build/3D_sim --example 8 --exact_computation_fallback false --datadir example_obj \
 --num_frames 200 --fps 30 --substeps 10 --max_substep_iters 150 \
 --fixed_iters --E 1.25e9 --nu 0.25 --thickness 0.001 \
 --solid_E 1.25e5 --solid_nu 0.25 --d_hat 0.0013286863816456527 --k_barrier 1000 \
 --outdir multi_physics_output --format geo \
  --use_simd true \
  --use_colored_ccd_guess true --colored_ccd_guess_iters 10

# Example 9: dynamic threaded bolt falling through a fixed nut
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 9 --fps 30 --exact_computation_fallback false --num_frames 150 \
  --substeps 10 --max_substep_iters 2 --fixed_iters --d_hat 0.00058 \
  --node_box_min 0.00025 --node_box_max 0.01 \
  --theta_box_min 0.005 --theta_box_max 0.1 --node_box_update_count 2 \
  --use_parallel true --use_simd false \
  --outdir bolt_and_nut_output --format geo

# Example 10: four horizontal layers of differently ordered Bunny/Spot/cube/gear groups; Bunny and Spot lie on their sides
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 10 --num_frames 20 --fps 30 --substeps 25 --max_substep_iters 23 --fixed_iters \
  --exact_computation_fallback false --ccd_exact_step_bound false \
  --E 1.25e9 --nu 0.25 --thickness 0.001 --solid_E 1.25e5 --solid_nu 0.25 \
  --d_hat 0.00208 --k_barrier 1000 --friction_coefficient 0 --use_ccd true \
  --node_box_min 0.00025 --node_box_max 0.01 --node_box_update_count 23 \
  --use_parallel true --use_simd true \
  --write_substeps false --outdir layered_multi_physics_output \
  --use_ccd_guess false --use_colored_ccd_guess true --use_colored_ccd_guess_level_based false \
  --colored_ccd_guess_iters 1 --colored_ccd_guess_fraction 1.0 \
  --format geo && \
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 10 --num_frames 200 --restart_frame 20 --fps 30 --substeps 10 --max_substep_iters 25 --fixed_iters \
  --exact_computation_fallback false --ccd_exact_step_bound false \
  --E 1.25e9 --nu 0.25 --thickness 0.001 --solid_E 1.25e5 --solid_nu 0.25 \
  --d_hat 0.00208 --k_barrier 1000 --friction_coefficient 0 --use_ccd true \
  --node_box_min 0.001 --node_box_max 0.01 \
  --node_box_update_count 25 --use_parallel true --use_simd true \
  --write_substeps false --format geo --outdir layered_multi_physics_output \
  --use_ccd_guess false --use_colored_ccd_guess false --use_colored_ccd_guess_level_based true \
  --colored_ccd_guess_iters 1 --colored_ccd_guess_fraction 0.98

# Example 11: rolled cloth unrolling down an SDF ramp
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 11 --fps 30 --num_frames 200 \
  --exact_computation_fallback true --ccd_exact_step_bound true \
  --substeps 10 --max_substep_iters 2 --node_box_update_count 2 --fixed_iters \
  --kB 0.0025 --friction_coefficient 0.1 \
  --use_parallel true --use_simd true \
  --use_ccd_guess false --use_colored_ccd_guess false --use_colored_ccd_guess_level_based true \
  --colored_ccd_guess_iters 2 --colored_ccd_guess_fraction 1.0 \
  --outdir rolled_cloth_output --format geo

# Example 12: three cloth layers with one fixed edge and one oscillating edge
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 12 --fps 30 --exact_computation_fallback false --ccd_exact_step_bound false --num_frames 200 \
  --substeps 10 --max_substep_iters 10 --fixed_iters \
  --node_box_min 0.0001 --node_box_max 0.01 --node_box_update_count 2 \
  --friction_coefficient 0.1 --friction_velocity_epsilon 0.01 \
  --kB 0.01 --gy 0 \
  --use_parallel true --use_simd true \
  --use_ccd_guess false --use_colored_ccd_guess false --use_colored_ccd_guess_level_based true \
  --colored_ccd_guess_iters 4 --colored_ccd_guess_fraction 1.0 \
  --outdir oscillating_cloth_layers_output --format geo

# Example 13: wrecking wall
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 13 --datadir example_obj --num_frames 45 --fps 30 \
  --substeps 18 --max_substep_iters 160 --fixed_iters --damping 1 \
  --use_parallel true --use_simd true \
  --wrecking_chain_density 11000 --wrecking_cube_density 900 \
  --d_hat 0.003 --k_barrier 6e9 --k_sdf 1e8 --eps_sdf 0.002 \
  --friction_coefficient 0 --exact_computation_fallback false --ccd_exact_step_bound false \
  --node_box_min 0.004 --node_box_max 0.03 \
  --theta_box_min 0.004 --theta_box_max 0.06 --node_box_update_count 20 \
  --outdir wrecking_ball_output --format geo && \
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 13 --datadir example_obj --restart_frame 45 --num_frames 300 --fps 30 \
  --substeps 14 --max_substep_iters 280 --fixed_iters --damping 1 \
  --use_parallel true --use_simd true \
  --wrecking_chain_density 11000 --wrecking_cube_density 900 \
  --d_hat 0.003 --k_barrier 6e9 --k_sdf 1e10 --eps_sdf 0.002 \
  --friction_coefficient 0 --exact_computation_fallback false --ccd_exact_step_bound false \
  --node_box_min 0.004 --node_box_max 0.025 \
  --theta_box_min 0.004 --theta_box_max 0.04 --node_box_update_count 20 \
  --outdir wrecking_ball_output --format geo

# Example 14: fifty free cloth sheets fall over the cylinder and spread onto the ground.
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 14 --exact_computation_fallback false --ccd_exact_step_bound false --num_frames 10 \
  --fps 30 --substeps 24 --max_substep_iters 3 --fixed_iters \
  --use_simd --use_parallel true --use_ccd true \
  --use_ccd_guess false --use_colored_ccd_guess false --use_colored_ccd_guess_level_based true \
  --colored_ccd_guess_iters 1 --colored_ccd_guess_fraction 1.0 \
  --E 1e6 --nu 0.3 --kB 0.001 --d_hat 0.0048 --k_barrier 1000 \
  --k_sdf 1e5 --eps_sdf 0.015 \
  --node_box_min 0.0002 --node_box_max 0.0025 --node_box_update_count 3 \
  --outdir cloth_stack_output --format geo && \
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 14 --exact_computation_fallback true --ccd_exact_step_bound true --restart_frame 10 --num_frames 120 \
  --fps 30 --substeps 16 --max_substep_iters 2 --fixed_iters \
  --use_simd --use_parallel true --use_ccd true \
  --use_ccd_guess false --use_colored_ccd_guess false --use_colored_ccd_guess_level_based true \
  --colored_ccd_guess_iters 1 --colored_ccd_guess_fraction 1.0 \
  --E 1e6 --nu 0.3 --kB 0.001 --d_hat 0.0048 --k_barrier 1000 \
  --k_sdf 1e5 --eps_sdf 0.015 \
  --node_box_min 0.0001 --node_box_max 0.0025 --node_box_update_count 2 \
  --outdir cloth_stack_output --format geo

# Example 15: two hundred free cloth sheets fall over the cylinder and spread onto the ground. (unsuccessful)
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 15 --exact_computation_fallback false --num_frames 9 \
  --fps 30 --substeps 40 --max_substep_iters 3 --fixed_iters \
  --use_simd --use_parallel true --use_ccd true \
  --use_ccd_guess true --use_colored_ccd_guess false \
  --E 1e6 --nu 0.25 --kB 0.001 --d_hat 0.0025 --k_barrier 10000 \
  --k_sdf 1e5 --eps_sdf 0.015 \
  --node_box_min 0.0001 --node_box_max 0.001 --node_box_update_count 3 \
  --outdir large_cloth_stack_output --format geo && \
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 15 --exact_computation_fallback false \
  --restart_frame 9 --num_frames 120 \
  --fps 30 --substeps 100 --max_substep_iters 4 --fixed_iters \
  --use_simd --use_parallel true --use_ccd true \
  --use_ccd_guess true --use_colored_ccd_guess false \
  --E 1e6 --nu 0.25 --kB 0.001 --d_hat 0.0048 --k_barrier 10000 \
  --k_sdf 1e5 --eps_sdf 0.015 \
  --node_box_min 0.0001 --node_box_max 0.003 --node_box_update_count 4 \
  --outdir large_cloth_stack_output --format geo

# Example 16: rigid chain net and mixed rigid-object drop
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 16 \
  --use_simd true \
  --exact_computation_fallback false \
  --num_frames 200 --fps 30 \
  --substeps 20 --max_substep_iters 150 --fixed_iters \
  --d_hat 0.001 --k_barrier 1e9 --k_sdf 1e8 --eps_sdf 0.002 \
  --friction_coefficient 0.1 \
  --outdir chain_net_rigid_objects_output --format geo

# Example 17: 300 rigid objects falling into a rigid box
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE \
./build/3D_sim --example 17 --num_frames 200 --fps 30 \
  --substeps 20 --max_substep_iters 50 --fixed_iters \
  --rigid_density 1000 --d_hat 0.001 --k_barrier 1e9 \
  --friction_coefficient 0.1 --use_ccd true \
  --exact_computation_fallback true --node_box_update_count 10 \
  --use_simd true --use_parallel true \
  --write_substeps false --format geo --outdir rigid_box_output

# Example 18: bike chain
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 18 --num_frames 230 --fps 30 \
  --substeps 25 --max_substep_iters 120 --fixed_iters \
  --use_simd true --use_parallel true \
  --use_ccd true \
  --exact_computation_fallback false --ccd_exact_step_bound false \
  --kpin 900 --k_barrier 3600 --d_hat 0.00003 --k_sdf 0 \
  --rigid_density 900 --friction_coefficient 0 --gy 0 --damping 1 \
  --bike_chain_motor_ramp_duration 2 \
  --bike_chain_motor_radius 0.14907119849998599 --bike_chain_shaft_span 0.15811388300841897 \
  --bike_chain_tension_distance 0.00541746139 --bike_chain_tension_duration 2 \
  --node_box_min 0.00002 --node_box_max 0.0001 \
  --theta_box_min 0.0004 --theta_box_max 0.008 --node_box_update_count 25 \
  --format geo --outdir bike_chain_output

# Example 19: chain winds onto the spool and lifts the anchor
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE \
./build/3D_sim --example 19 --fps 30 --datadir example_obj --num_frames 600 \
  --substeps 20 --max_substep_iters 20 --fixed_iters \
  --kpin 1e7 --k_barrier 1e8 \
  --node_box_min 0.0005 --node_box_max 0.1 \
  --theta_box_min 0.001 --theta_box_max 0.01 \
  --use_simd true \
  --exact_computation_fallback false \
  --outdir chain_anchor_output

# Example 20: frictional arch settling
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE \
./build/3D_sim --example 20 --fps 30 --datadir example_obj --num_frames 200 \
  --substeps 1 --max_substep_iters 10 --fixed_iters \
  --friction_coefficient 0.5 --friction_velocity_epsilon 0.001 \
  --d_hat 0.05 --k_barrier 1e7 --k_sdf 1e10 \
  --node_box_min 0.01 --node_box_max 0.2 \
  --theta_box_min 0.001 --theta_box_max 0.05 --node_box_update_count 5 \
  --use_simd true \
  --exact_computation_fallback false \
  --outdir arch_output

# Example 20: arch without friction
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE \
./build/3D_sim --example 20 --fps 30 --datadir example_obj --num_frames 200 \
  --substeps 1 --max_substep_iters 10 --fixed_iters \
  --friction_coefficient 0 --friction_velocity_epsilon 0.001 \
  --d_hat 0.05 --k_barrier 1e7 --k_sdf 1e10 \
  --node_box_min 0.01 --node_box_max 0.2 \
  --theta_box_min 0.001 --theta_box_max 0.05 --node_box_update_count 5 \
  --use_simd true --exact_computation_fallback false \
  --outdir arch_frictionless_output

# Example 21: crank-driven hyperboloid gears
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE \
./build/3D_sim --example 21 --datadir example_obj \
  --num_frames 360 --fps 30 --substeps 10 --max_substep_iters 10 --fixed_iters \
  --hyperboloid_drive_speed 30 --d_hat 0.0001 --k_barrier 1e5 --kpin 1e5 \
  --node_box_min 5e-6 --node_box_max 0.001 \
  --theta_box_min 0.0025 --theta_box_max 0.005 --node_box_update_count 10 \
  --use_simd true --exact_computation_fallback false \
  --outdir hyperboloid_gears_output --format geo

# Example 22: compact full-mesh gear train on 19 fixed shafts
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE \
OMP_PROC_BIND=spread OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
./build/3D_sim --example 22 --datadir example_obj \
  --num_frames 500 --fps 30 --substeps 9 --max_substep_iters 42 --fixed_iters \
  --gear_system_drive_pins 1 --gear_system_drive_speed 30 --kpin 50 \
  --d_hat 0.000020 --k_barrier 1000 --friction_coefficient 0.15 \
  --node_box_min 2e-7 --node_box_max 7e-5 \
  --theta_box_min 0.002 --theta_box_max 0.012 --node_box_update_count 42 \
  --use_simd true --exact_computation_fallback false \
  --outdir gear_system_one_pin_k50_ccw --format geo
```

### DAT scene commands

These commands run the native CPU DAT solver with `--use_dat`. The budgets
below are **substeps per frame × iterations per substep**; `--fixed_iters`
keeps the requested iteration count. Material, contact, and motion settings
match the corresponding examples above. DAT uses its filtered inertial
predictor and collision-detection checkpoints instead of the GS initial-guess
and motion-box controls.

| Example | Substeps × iterations |
|---|---|
| 1 | 10 × 10 |
| 9 | 32 × 18 |
| 10, phase 1 (frames 1–20) | 64 × 32 |
| 10, phase 2 (frames 21–200) | 20 × 10 |
| 11 | 10 × 10 |
| 12 | 10 × 10 |
| 14 | 20 × 10 |
| 19 | 48 × 40 |

Each example uses a separate DAT output folder. Example 10's second command
continues from the first command's frame-20 checkpoint in the same folder.

```bash
# Example 1: twisting cloth, DAT 10 × 10
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 1 --fps 30 --num_frames 240 \
  --use_dat --fixed_iters --substeps 10 --max_substep_iters 10 \
  --E 115000 --nu 0.25 --kB 0.009 --kpin 1e9 --twist_rate 0.5 \
  --d_hat 0.005 --k_barrier 100 \
  --use_simd true --use_parallel true \
  --outdir twisting_cloth_dat_output --format geo

# Example 9 with DAT 32 × 18.
taskset --cpu-list 0-63 env OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE \
  OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=close OMP_PLACES=cores \
  ./build/3D_sim --example 9 --use_dat --fixed_iters --fps 30 --num_frames 150 \
  --substeps 32 --max_substep_iters 18 --d_hat 0.00058 \
  --dat_collision_detection_interval 6 --exact_computation_fallback false \
  --use_parallel true --use_simd false --format geo --outdir example9_dat_s32_i18

# Example 10, phase 1: layered mixed scene, DAT 64 × 32 through frame 20
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 10 --datadir example_obj --fps 30 --num_frames 20 \
  --use_dat --fixed_iters --substeps 64 --max_substep_iters 32 \
  --E 1.25e9 --nu 0.25 --thickness 0.001 --solid_E 1.25e5 --solid_nu 0.25 \
  --d_hat 0.00208 --k_barrier 1000 --friction_coefficient 0 \
  --use_simd true --use_parallel true \
  --outdir layered_multi_physics_dat_output --format geo && \
# Example 10, phase 2: restart at frame 20, DAT 20 × 10 through frame 200
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 10 --datadir example_obj --fps 30 --num_frames 200 --restart_frame 20 \
  --use_dat --fixed_iters --substeps 20 --max_substep_iters 10 \
  --E 1.25e9 --nu 0.25 --thickness 0.001 --solid_E 1.25e5 --solid_nu 0.25 \
  --d_hat 0.00208 --k_barrier 1000 --friction_coefficient 0 \
  --use_simd true --use_parallel true \
  --outdir layered_multi_physics_dat_output --format geo

# Example 11: rolled cloth, DAT 10 × 10
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 11 --fps 30 --num_frames 200 \
  --use_dat --fixed_iters --substeps 10 --max_substep_iters 10 \
  --kB 0.0025 --friction_coefficient 0.1 \
  --use_simd true --use_parallel true \
  --outdir rolled_cloth_dat_output --format geo

# Example 12: oscillating cloth layers, DAT 10 × 10
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 12 --fps 30 --num_frames 200 \
  --use_dat --fixed_iters --substeps 10 --max_substep_iters 10 \
  --friction_coefficient 0.1 --friction_velocity_epsilon 0.01 \
  --kB 0.01 --gy 0 \
  --use_simd true --use_parallel true \
  --outdir oscillating_cloth_layers_dat_output --format geo

# Example 14: fifty falling cloth sheets, DAT 20 × 10
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 14 --fps 30 --num_frames 120 \
  --use_dat --fixed_iters --substeps 20 --max_substep_iters 10 \
  --E 1e6 --nu 0.3 --kB 0.001 --d_hat 0.0048 --k_barrier 1000 \
  --k_sdf 1e5 --eps_sdf 0.015 \
  --use_simd true --use_parallel true \
  --outdir cloth_stack_dat_output --format geo

# Example 19: chain and anchor, DAT 48 × 40
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/3D_sim --example 19 --datadir example_obj --fps 30 --num_frames 600 \
  --use_dat --fixed_iters --substeps 48 --max_substep_iters 40 \
  --kpin 1e7 --k_barrier 1e8 \
  --use_simd true --use_parallel true \
  --outdir chain_anchor_dat_output --format geo
```

## Build and test

The quick-start build skips tests and developer tools. To enable and run the
test suite, install GoogleTest, then use:

```sh
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build -j 64
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
ctest --test-dir build --output-on-failure
```

List discovered tests with `ctest --test-dir build -N`, or run a test binary
directly:

```sh
OMP_NUM_THREADS=64 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=ACTIVE OMP_PROC_BIND=spread OMP_PLACES=cores \
./build/make_shape_test
```

Set `-DIPC_BUILD_TOOLS=ON` to build `generate_golden`, which rewrites regression
fixtures; it is not needed to run simulations.

### CCD testing data

The [CCD benchmarks](ccd_testing_data/README.md) document the test inputs,
comparison results, and source credits. Each comparison reports reference
hits and misses, false positives, and false negatives.

- **Linear CCD** compares our detector with Tight Inclusion on queries
  with one moving vertex, generated from public NYU archives.
  [Handcrafted data](https://archive.nyu.edu/handle/2451/61519) ·
  [Simulation data](https://archive.nyu.edu/handle/2451/61520) ·
  [Query generation](ccd_testing_data/linear/README.md) ·
  [Comparison results](ccd_testing_data/linear/published_comparison.csv)
- **Rigid CCD** compares our detector with Rigid IPC on vertex–triangle
  and edge–edge queries under translation and fixed-axis rotation.
  [Inputs and replay instructions](ccd_testing_data/rigid_ccd_replay/README.md) ·
  [Comparison results](ccd_testing_data/rigid_ccd_replay/rigid_motion_comparison.csv)

## Troubleshooting

| Issue | What to check |
|---|---|
| CMake cannot find Boost, OpenMP, or GoogleTest | Install the dependency and, for nonstandard locations, supply its CMake package/prefix path. GoogleTest can be skipped with `-DBUILD_TESTING=OFF`. |
| First configuration cannot fetch dependencies | CMake needs Git and network access to download the pinned dependencies. |
| A scene cannot open an OBJ or TetGen file | Run from `3D_IPC/` and check the [scene assets](#scene-assets); Example 4 needs your own `--datadir`. |
| Startup rejects `d_hat` | In scenes with deformable nodes, its effective value must not exceed half the shortest mesh edge. Pure rigid scenes exclude same-body contact and skip this edge-length check. Smaller scene gaps may impose stricter limits; use the scene preset or lower it. |
| Results were replaced | Fresh runs recreate `outdir`; use a new folder or `--restart_frame` with an existing checkpoint. |
| A full scene takes much longer than the quick start | Mesh resolution, substeps, and iteration counts all affect cost. Start with fewer frames; only use resolution flags belonging to that scene. |

## Source guide

- [example.cpp](example.cpp): scene geometry, motion, and scene-specific presets.
- [ipc_args.h](ipc_args.h): complete CLI options and defaults.
- [simulation.cpp](simulation.cpp) and [simulation.h](simulation.h): frame loop,
  time stepping, solver selection, and output.
- [solver.cpp](solver.cpp), [physics.cpp](physics.cpp), and
  [solid_ipc.cpp](solid_ipc.cpp): cloth, rigid, and solid solving and energies.
- [broad_phase.cpp](broad_phase.cpp), [ccd.cpp](ccd.cpp), and
  [safe_step.cpp](safe_step.cpp): collision candidates and safe updates.
- [initial_guess.cpp](initial_guess.cpp): global and collision-colored CCD
  predictors.
- [DAT.cpp](DAT.cpp) and [rigid_dat_trajectory.h](rigid_dat_trajectory.h):
  checkpoint contact filtering and certified rigid trajectories.
- [jacobi_step.cpp](jacobi_step.cpp): frozen deformable Jacobi proposals.
- [output.cpp](output.cpp) and [state_io.cpp](state_io.cpp): exports and restart state.
- [CMakeLists.txt](CMakeLists.txt): build options and dependencies.
- [lean_proof_check/](lean_proof_check/README.md): Lean proofs of the core
  mathematical properties, their assumptions, property audit and check results.

## Acknowledgments

The core IPC contact formulation follows:

> Minchen Li, Zachary Ferguson, Teseo Schneider, Timothy Langlois, Denis Zorin,
> Daniele Panozzo, Chenfanfu Jiang, and Danny M. Kaufman. *Incremental Potential
> Contact: Intersection- and Inversion-Free, Large-Deformation Dynamics.*
> ACM Transactions on Graphics 39(4), Article 49, 2020.
> [Project page](https://ipc-sim.github.io/)

We thank the authors of Incremental Potential Contact for their foundational
work and for making the original
[IPC reference implementation](https://github.com/ipc-sim/IPC) publicly available.

Rigid-body IPC background and reference scenes:

> Zachary Ferguson, Minchen Li, Teseo Schneider, Francisca Gil-Ureta, Timothy
> Langlois, Chenfanfu Jiang, Denis Zorin, Danny M. Kaufman, and Daniele Panozzo.
> *Intersection-Free Rigid Body Dynamics.* ACM Transactions on Graphics 40(4),
> Article 183, 2021. [Project page](https://ipc-sim.github.io/rigid-ipc/)

The global CCD initial guess for simultaneous vertex motion uses
[**Tight-Inclusion CCD**](https://github.com/Continuous-Collision-Detection/Tight-Inclusion):

> Bolun Wang, Zachary Ferguson, Teseo Schneider, Xin Jiang, Marco Attene, and
> Daniele Panozzo. *A Large Scale Benchmark and an Inclusion-Based Algorithm
> for Continuous Collision Detection.* ACM Transactions on Graphics 40(5),
> Article 188, 2021. [doi:10.1145/3460775](https://doi.org/10.1145/3460775)

The library is fetched automatically at configure time via CMake's
`FetchContent`. See its repository for license and citation details.

Our friction model follows:

> Anka He Chen, Ziheng Liu, Yin Yang, and Cem Yuksel. *Vertex Block Descent.*
> ACM Transactions on Graphics 43(4), Article 116, July 2024.
> [doi:10.1145/3658179](https://doi.org/10.1145/3658179)

Related solver references: [OGC (2025)](https://doi.org/10.1145/3731205) and
[DAT (2026)](https://arxiv.org/abs/2604.15513).

The discrete-shell bending model follows:

> Eitan Grinspun, Anil N. Hirani, Mathieu Desbrun, and Peter Schröder.
> *Discrete Shells.* ACM SIGGRAPH/Eurographics Symposium on Computer Animation,
> 62–67, 2003. [Project page](https://multires.caltech.edu/pubs/DS-CDROM/)

The corotated elasticity model is described in:

> Alexey Stomakhin, Russell Howes, Craig Schroeder, and Joseph M. Teran.
> *Energetically Consistent Invertible Elasticity.* ACM SIGGRAPH/Eurographics
> Symposium on Computer Animation, 25–32, 2012.
> [doi:10.2312/SCA/SCA12/025-032](https://doi.org/10.2312/SCA/SCA12/025-032)

The SVD routine and its CPU/GPU adaptations follow:

> Theodore Gast, Chuyuan Fu, Chenfanfu Jiang, and Joseph Teran. *Implicit-shifted
> Symmetric QR Singular Value Decomposition of 3x3 Matrices.* UCLA Mathematics
> Department Technical Report CAM16-19, 2016.
> [Technical report](https://ww3.math.ucla.edu/camreport/cam16-19.pdf)
