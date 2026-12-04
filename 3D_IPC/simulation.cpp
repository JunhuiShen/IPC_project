#include "example.h"
#include "mesh_utils.h"
#include "physics.h"
#include "simulation.h"
#include "solver.h"
#include "state_io.h"
#include "output.h"
#include "ipc_args.h"
#include "broad_phase.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <vector>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    IPCArgs3D args;
    if (!args.parse(argc, argv)) return 1;

    SimParams params = SimParams::zeros();
    try {
        params = args.to_sim_params();
    } catch (const std::invalid_argument& error) {
        std::cerr << "Error: " << error.what() << "\n";
        return 1;
    }
    const int num_frames = args.num_frames;
    const ExportFormat fmt = args.to_export_format();

    RefMesh ref_mesh;
    DeformedState state;
    std::vector<Vec2> X;
    std::vector<Pin> pins;
    TwistSpec          twist_spec;
    CylinderTwistSpec  cyl_twist_spec;
    TwistUntwistSpec   tu_spec;
    OscillatingClothLayersSpec oscillating_layers_spec;

    std::vector<Vec3> static_x;
    std::vector<int>  static_tris;
    GearSystemDisplay gear_display;

    if      (args.example == 1) build_twisting_cloth_example(args, ref_mesh, state, X, pins, twist_spec);
    else if (args.example == 2) build_two_cylinder_twist_example(args, ref_mesh, state, X, pins, params, static_x, static_tris, cyl_twist_spec);
    else if (args.example == 3) build_twist_untwist_example(args, ref_mesh, state, X, pins, params, static_x, static_tris, tu_spec);
    else if (args.example == 4) build_avatar_clothing_example(args, ref_mesh, state, pins, params, static_x, static_tris);
    else if (args.example == 5) build_rotating_tennis_racket_example(args, ref_mesh, state, X, pins, params);
    else if (args.example == 6) build_rotating_space_tool_example(args, ref_mesh, state, X, pins, params);
    else if (args.example == 7) build_twenty_rigid_polygon_static_stack_example(args, ref_mesh, state, X, pins, params, static_x, static_tris);
    else if (args.example == 8) build_two_bunny_spot_cube_gear_cycles_on_pinned_cloth_example(args, ref_mesh, state, X, pins, params);
    else if (args.example == 9) build_dynamic_bolt_into_fixed_nut_example(args, ref_mesh, state, X, pins, params);
    else if (args.example == 10) build_four_bunny_spot_cube_gear_rows_on_pinned_cloth_example(args, ref_mesh, state, X, pins, params);
    else if (args.example == 11) build_cloth_unrolling_down_fixed_ramp_example(args, ref_mesh, state, X, pins, params, static_x, static_tris);
    else if (args.example == 12) build_oscillating_cloth_layers_example(args, ref_mesh, state, X, pins, params, oscillating_layers_spec);
    else if (args.example == 13) build_wrecking_ball_example(args, ref_mesh, state, X, pins, params, static_x, static_tris);
    else if (args.example == 14 || args.example == 15) build_cloth_cylinder_drop_example(args, ref_mesh, state, X, pins, params, static_x, static_tris);
    else if (args.example == 16) build_chain_net_ball_example(args, ref_mesh, state, X, pins, params);
    else if (args.example == 17) build_rigid_objects_in_box_example(args, ref_mesh, state, X, pins, params);
    else if (args.example == 18) build_bike_chain_example(args, ref_mesh, state, X, pins, params);
    else if (args.example == 19) build_anchor_example(args, ref_mesh, state, X, pins, params);
    else if (args.example == 20) build_arch_example(args, ref_mesh, state, X, pins, params, static_x, static_tris);
    else if (args.example == 21) build_hyperboloid_gears_example(args, ref_mesh, state, X, pins, params);
    else if (args.example == 22) {
        try {
            build_gear_system_example(args, ref_mesh, state, X, pins, params,
                                      fmt == ExportFormat::GEO ? &gear_display : nullptr);
        } catch (const std::exception& error) {
            std::cerr << "Error: " << error.what() << "\n";
            return 1;
        }
    }
    else {
        std::cerr << "Unknown --example " << args.example << ". Valid values: 1 through 22.\n";
        return 1;
    }

    PinTargetUpdater pin_updater = nullptr;
    if (args.example == 1) {
        pin_updater = [&twist_spec](std::vector<Pin>& p, double t) {
            update_twist_pins(p, twist_spec, t);
        };
    } else if (args.example == 2) {
        // SDF axes must co-rotate with the pin targets every substep; per-frame
        // sync left the SDF lagging the pin by half a frame, which manifested
        // as one-sided penetration on the strips that yaw into the lag.
        pin_updater = [&cyl_twist_spec, &params](std::vector<Pin>& p, double t) {
            update_cylinder_twist_pins(p, cyl_twist_spec, t);
            update_cylinder_sdfs(params, cyl_twist_spec, t);
        };
    } else if (args.example == 3) {
        // Pin and SDF axis yaw in lock-step per substep, so the wrap pin
        // never sits inside a lagging SDF mid-step.
        pin_updater = [&tu_spec, &params](std::vector<Pin>& p, double t) {
            update_twist_untwist_pins(p, tu_spec, t);
            update_twist_untwist_sdf(params, tu_spec, t);
        };
    } else if (args.example == 4) {
        // TODO: avatar clothing pin updater
    } else if (args.example == 12) {
        pin_updater = [&oscillating_layers_spec](
                          std::vector<Pin>& p, double t) {
            update_oscillating_cloth_layer_pins(
                p, oscillating_layers_spec, t);
        };
    }

    const int num_vertices = static_cast<int>(state.deformed_positions.size());
    const std::size_t num_rigid_bodies = ref_mesh.total_mass.size();
    if (ref_mesh.node_to_rb.empty()) {
        if (num_rigid_bodies != 0) {
            throw std::invalid_argument("rigid scene is missing its node ownership map");
        }
        ref_mesh.node_to_rb.assign(num_vertices, -1);
    }
    if (ref_mesh.node_to_rb.size() != state.deformed_positions.size()) {
        throw std::invalid_argument("node_to_rb size does not match the particle count");
    }

    bool has_deformable = false;
    for (const int owner : ref_mesh.node_to_rb) {
        if (owner < -1 || owner >= static_cast<int>(num_rigid_bodies)) {
            throw std::invalid_argument("invalid node_to_rb entry");
        }
        has_deformable = has_deformable || owner < 0;
    }
    const bool has_rigid = num_rigid_bodies > 0;
    if (ref_mesh.rb_update_modes.size() != num_rigid_bodies) {
        throw std::invalid_argument(
            "rigid scene is missing its update-mode labels");
    }
    const bool has_solid = !ref_mesh.tet_nodes.empty();
    const bool is_mixed = has_rigid && has_deformable;
    const bool uses_general_solver = is_mixed || has_solid;
    try {
        validate_dat_scene(ref_mesh, params, &state);
        validate_jacobi_level_based_ccd_scene(ref_mesh, params);
    } catch (const std::invalid_argument& error) {
        std::cerr << "Error: " << error.what() << "\n";
        return 1;
    }
    if (params.use_cloth_grid && (has_rigid || has_solid)) {
        std::cerr << "Error: --use_cloth_grid is available only for the basic cloth solver; rigid, solid, and mixed scenes are unsupported\n";
        return 1;
    }
    if (is_mixed && params.use_ogc) {
        throw std::invalid_argument("mixed deformable-rigid scenes do not support OGC mode");
    }
    if (is_mixed) {
        for (const Pin& pin : pins) {
            if (pin.vertex_index < 0
                || pin.vertex_index >= num_vertices) {
                throw std::out_of_range(
                    "mixed-scene pin vertex is out of range");
            }
            if (ref_mesh.node_to_rb[pin.vertex_index] >= 0) {
                throw std::invalid_argument(
                    "mixed scenes do not support pins on rigid proxy nodes");
            }
        }
    }
    if (has_rigid && ref_mesh.mass.size() != state.deformed_positions.size()) {
        throw std::invalid_argument("rigid scene has an incomplete nodal mass array");
    }
    if (uses_general_solver)
        ref_mesh.build_deformable_lumped_mass(params.density, params.thickness);
    else if (!has_rigid)
        ref_mesh.build_lumped_mass(params.density, params.thickness);
    VertexTriangleMap adj = build_incident_triangle_map(ref_mesh.tris);

    // Retain the shortest-edge guard for deformable self-contact. Pure rigid
    // scenes exclude all same-body pairs, so tiny tessellation edges (such as
    // the boolean seams in Example 21's stand) do not limit inter-body d_hat.
    if (has_deformable && params.d_hat > 0.0) {
        double min_edge_len = std::numeric_limits<double>::max();
        const int nt = static_cast<int>(ref_mesh.tris.size()) / 3;
        for (int t = 0; t < nt; ++t) {
            const int v0 = ref_mesh.tris[3 * t + 0];
            const int v1 = ref_mesh.tris[3 * t + 1];
            const int v2 = ref_mesh.tris[3 * t + 2];
            min_edge_len = std::min(min_edge_len, (state.deformed_positions[v1] - state.deformed_positions[v0]).norm());
            min_edge_len = std::min(min_edge_len, (state.deformed_positions[v2] - state.deformed_positions[v1]).norm());
            min_edge_len = std::min(min_edge_len, (state.deformed_positions[v0] - state.deformed_positions[v2]).norm());
        }
        const double d_hat_limit = 0.5 * min_edge_len;
        if (params.d_hat > d_hat_limit) {
            std::cerr << "Error: d_hat (" << params.d_hat
                      << ") > 0.5 * minimum edge length (" << d_hat_limit
                      << ", min_edge_len = " << min_edge_len
                      << "). Barrier activation distance must not exceed half "
                         "the shortest edge in the mesh.\n";
            return 1;
        }
    }

    BroadPhase broad_phase;

    std::cout << "Vertices:  " << state.deformed_positions.size() << "\n";
    std::cout << "Triangles: " << ref_mesh.tris.size() / 3 << "\n";
    if (params.use_dat || params.use_ogc) {
        std::cout << "Solver: "
                  << (params.use_ogc ? "isotropic OGC" : "planar DAT")
                  << " (gamma=" << params.dat_gamma
                  << ", query_radius=" << params.resolved_dat_query_radius()
                  << ", node_box_padding=" << params.dat_node_box_padding << ")\n"
                  << (params.dat_inertial_predictor
                      ? "Initial guess: filtered inertial predictor\n" : "Initial guess: previous positions and rigid poses\n");
    }
    if (params.use_jacobi_level_based_ccd) {
        std::cout << "Deformable solver: Jacobi with level-based colored linear CCD"
                  << " (updating sweeps per Jacobi iteration=" << params.colored_ccd_guess_iters
                  << ", plus one discarded probe when the cap is positive)\n"
                  << "CCD target: current positions + full Jacobi displacement (colored target fraction is not applied)\n"
                  << "Deformable initial guess: previous positions (Jacobi CCD skips initial guesses)\n";
    }
    if (!params.use_dat && !params.use_ogc && !params.use_jacobi_level_based_ccd
        && (params.use_colored_ccd_guess || params.use_colored_ccd_guess_level_based)) {
        if (!has_deformable && !params.use_colored_ccd_guess_level_based)
            std::cout << "Colored CCD initial guess: ignored for rigid-only scenes\n";
        else {
            std::cout << "Initial guess: "
                      << (params.use_colored_ccd_guess_level_based
                          ? "level-based collision-colored linear CCD" : "collision-colored linear CCD");
            if (params.colored_ccd_guess_fraction == 1.0)
                std::cout << ", target=x_hat";
            else
                std::cout << ", target=x^n+" << params.colored_ccd_guess_fraction
                          << "*(x_hat-x^n)";
            std::cout << ", sweeps=" << params.colored_ccd_guess_iters;
            if (params.use_colored_ccd_guess_level_based && params.colored_ccd_guess_iters > 0)
                std::cout << " (plus one discarded trial sweep)";
            if (has_rigid && params.use_colored_ccd_guess_level_based)
                std::cout << " (body translations use one step per body, followed by rotational CCD from "
                          << params.colored_ccd_guess_rotation_fraction << " * omega_n)";
            else if (has_rigid)
                std::cout << " (rigid bodies fixed during guess)";
            std::cout << "\n";
        }
    }
    if (!params.use_dat && !params.use_jacobi_level_based_ccd
        && !params.use_cloth_grid && !params.use_ogc) {
        std::cout << "Gauss-Seidel solver: "
                  << (uses_general_solver ? "general" : has_rigid ? "rb" : "cloth")
                  << (params.use_simd ? " (SIMD)\n" : " (scalar)\n");
    }
    if (num_rigid_bodies > 0)
        std::cout << "Rigid bodies: " << num_rigid_bodies << "\n";

    const std::string& outdir = args.outdir;
    const int restart_frame = args.restart_frame;
    const bool export_mounted_gears = !gear_display.wheel_colors.empty();
    const std::string mounted_outdir = (fs::path(outdir) / "mounted_geo").string();
    std::vector<Vec3> mounted_positions;
    std::vector<int> mounted_triangles;
    std::vector<Vec3> mounted_colors;
    if (export_mounted_gears) {
        mounted_positions = state.deformed_positions;
        mounted_positions.insert(mounted_positions.end(), gear_display.mount_positions.begin(),
                                 gear_display.mount_positions.end());
        mounted_triangles = ref_mesh.tris;
        for (const int index : gear_display.mount_triangles)
            mounted_triangles.push_back(num_vertices + index);
        mounted_colors = gear_display.wheel_colors;
        mounted_colors.insert(mounted_colors.end(), gear_display.mount_colors.begin(),
                              gear_display.mount_colors.end());
    }

    const auto write_frame = [&](int frame, const std::vector<Vec3>& positions) {
        export_frame(outdir, frame, positions, ref_mesh.tris, fmt, nullptr,
                     export_mounted_gears ? &gear_display.wheel_colors : nullptr);
        if (export_mounted_gears) {
            std::copy(positions.begin(), positions.end(), mounted_positions.begin());
            export_frame(mounted_outdir, frame, mounted_positions, mounted_triangles,
                         ExportFormat::GEO, nullptr, &mounted_colors);
        }
    };

    const char* collider_ext = (fmt == ExportFormat::GEO) ? ".geo"
                             : (fmt == ExportFormat::PLY) ? ".ply"
                             : (fmt == ExportFormat::USD) ? ".usda" : ".obj";

    auto write_collider_mesh = [&](const std::string& path) {
        if      (fmt == ExportFormat::GEO) export_geo(path, static_x, static_tris);
        else if (fmt == ExportFormat::PLY) export_ply(path, static_x, static_tris);
        else if (fmt == ExportFormat::USD) export_usd(path, static_x, static_tris);
        else                               export_obj(path, static_x, static_tris);
    };

    auto frame_collider_path = [&](int f) {
        std::ostringstream oss;
        oss << outdir << "/collider_"
            << std::setw(4) << std::setfill('0') << f << collider_ext;
        return oss.str();
    };

    // Examples whose visible collider moves over time get a per-frame export
    // (example 2's rotating cylinders, example 3's moving plates). Others keep
    // the one-time "static_colliders".
    const bool collider_is_dynamic = (args.example == 2 || args.example == 3 || args.example == 4);

    // Geometry and checkpoints read the same completed state. Overlap their
    // independent writes, then wait before the next frame can change it.
    const auto start_checkpoint = [&](int frame, bool has_geometry_output) {
        const auto policy = params.use_parallel && has_geometry_output
            ? std::launch::async | std::launch::deferred
            : std::launch::deferred;
        return std::async(policy, [&outdir, &state, frame] {
            serialize_state(outdir, frame, state);
        });
    };

    if (restart_frame < 0) {
        if (fs::exists(outdir)) fs::remove_all(outdir);
        fs::create_directories(outdir);
    } else {
        if (!fs::exists(outdir)) {
            std::cerr << "Error: restart requested but output directory does not exist: " << outdir << "\n";
            return 1;
        }
        if (!deserialize_state(outdir, restart_frame, state)) {
            std::cerr << "Error: failed to load restart frame " << restart_frame << "\n";
            return 1;
        }
        if (state.deformed_positions.size() != ref_mesh.node_to_rb.size()
            || state.x_coms.size() != num_rigid_bodies) {
            std::cerr << "Error: restart frame " << restart_frame << " has "
                      << state.deformed_positions.size() << " vertices and " << state.x_coms.size()
                      << " rigid bodies. Example " << args.example << " expects " << num_vertices
                      << " vertices and " << num_rigid_bodies << " rigid bodies.\n";
            return 1;
        }
    }

    if (export_mounted_gears) {
        fs::create_directories(mounted_outdir);
        const std::string mount_path = outdir + "/shaft_and_base.geo";
        if (restart_frame < 0 || !fs::exists(mount_path)) {
            export_geo(mount_path, gear_display.mount_positions, gear_display.mount_triangles,
                       nullptr, &gear_display.mount_colors);
        }
    }

    if (restart_frame < 0) {
        auto checkpoint = start_checkpoint(0, true);
        write_frame(0, state.deformed_positions);
        if (!static_x.empty()) {
            if (collider_is_dynamic) {
                write_collider_mesh(frame_collider_path(0));
            } else {
                write_collider_mesh(outdir + "/static_colliders" + collider_ext);
            }
        }
        checkpoint.get();
    }

    using Clock = std::chrono::steady_clock;
    auto sim_start = Clock::now();
    double total_solver_ms = 0.0;

    int start_frame = (restart_frame >= 0) ? (restart_frame + 1) : 1;

    for (int frame_index = start_frame; frame_index <= num_frames; ++frame_index) {
        auto solver_start = Clock::now();
        SolverResult result;

        SubstepCallback substep_cb = nullptr;
        if (params.write_substeps) {
            substep_cb = [&](int global_sub, const std::vector<Vec3>& pos) {
                write_frame(global_sub + 1, pos);
            };
        }

        if (uses_general_solver) {
            result = advance_one_frame_general(
                state, ref_mesh, adj, pins, params, broad_phase,
                frame_index, pin_updater, substep_cb, outdir);
        } else if (has_rigid) {
            result = advance_one_frame_rb(
                state, ref_mesh, params, broad_phase, frame_index, substep_cb);
        } else {
            result = advance_one_frame(
                state, ref_mesh, adj, pins, params, broad_phase,
                frame_index, pin_updater, substep_cb, outdir);
        }

        if (!result.converged) {
            std::cerr << "Error: solver failed to converge at frame " << frame_index
                      << " (max_substep_iters = " << params.max_global_iters << ")\n";
            return 1;
        }

        auto solver_end = Clock::now();
        double solver_ms = std::chrono::duration<double, std::milli>(solver_end - solver_start).count();
        total_solver_ms += solver_ms;

        if (result.has_residual_components) {
            const auto residual_text = [](double residual) {
                std::ostringstream text;
                text << std::scientific << std::setprecision(6) << residual;
                return text.str();
            };
            std::ostringstream time_text;
            time_text << std::fixed << std::setprecision(3)
                      << solver_ms << " ms";

            constexpr int row_width = 9;
            constexpr int residual_width = 16;
            constexpr int iterations_width = 12;
            constexpr int time_width = 14;
            std::cout << "Frame " << std::setw(4) << frame_index << "\n"
                      << std::left
                      << std::setw(row_width) << ""
                      << " | " << std::setw(residual_width) << "cloth"
                      << " | " << std::setw(residual_width) << "solid"
                      << " | " << std::setw(residual_width) << "rigid body"
                      << " | " << std::setw(residual_width) << "total residual"
                      << " | " << std::setw(iterations_width) << "global_iters"
                      << " | " << std::setw(time_width) << "solver_time" << "\n"
                      << std::setw(row_width) << "initial"
                      << " | " << std::setw(residual_width)
                      << residual_text(result.initial_cloth_residual)
                      << " | " << std::setw(residual_width)
                      << residual_text(result.initial_solid_residual)
                      << " | " << std::setw(residual_width)
                      << residual_text(result.initial_rigid_residual)
                      << " | " << std::setw(residual_width)
                      << residual_text(result.initial_residual)
                      << " | " << std::setw(iterations_width) << ""
                      << " | " << std::setw(time_width) << "" << "\n"
                      << std::setw(row_width) << "final"
                      << " | " << std::setw(residual_width)
                      << residual_text(result.final_cloth_residual)
                      << " | " << std::setw(residual_width)
                      << residual_text(result.final_solid_residual)
                      << " | " << std::setw(residual_width)
                      << residual_text(result.final_rigid_residual)
                      << " | " << std::setw(residual_width)
                      << residual_text(result.final_residual)
                      << " | " << std::setw(iterations_width)
                      << result.iterations
                      << " | " << std::setw(time_width) << time_text.str()
                      << std::right << "\n\n";
        } else {
            std::cout << "Frame " << std::setw(4) << frame_index;
            if (result.has_residual) {
                std::cout << std::scientific << std::setprecision(6);
                std::cout << " | initial_residual = "
                          << result.initial_residual
                          << " | final_residual = "
                          << result.final_residual;
            }
            std::cout << " | global_iters = " << std::setw(3)
                      << result.iterations
                      << " | solver_time = " << std::fixed
                      << std::setprecision(3) << solver_ms << " ms\n";
        }

        auto checkpoint = start_checkpoint(frame_index,
            !params.write_substeps || (collider_is_dynamic && !static_x.empty()));
        if (!params.write_substeps)
            write_frame(frame_index, state.deformed_positions);

        if (collider_is_dynamic && !static_x.empty()) {
            // SDF was already advanced per substep by pin_updater; the visual
            // mesh only needs a per-frame refresh for the export.
            const double t_frame = frame_index / params.fps;
            if      (args.example == 2) update_cylinder_visuals     (static_x, cyl_twist_spec, t_frame);
            else if (args.example == 3) update_twist_untwist_visual (static_x, tu_spec,        t_frame);
            // example 4: TODO avatar visual update
            write_collider_mesh(frame_collider_path(frame_index));
        }

        checkpoint.get();
    }

    auto sim_end = Clock::now();
    double total_sim_ms = std::chrono::duration<double, std::milli>(sim_end - sim_start).count();

    std::cout << "\nSimulation finished.\n";
    std::cout << "Total simulation time: " << std::fixed << std::setprecision(3) << total_sim_ms << " ms\n";
    std::cout << "Total solver time:     " << total_solver_ms << " ms\n";
    std::cout << "Average solver time:   " << (total_solver_ms / std::max(1, num_frames - start_frame + 1)) << " ms/frame\n";
    return 0;
}
