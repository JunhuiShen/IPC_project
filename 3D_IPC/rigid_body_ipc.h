#pragma once

#include "quaternion_math.h"
#include <array>
#include <utility>
#include <vector>

struct DeformedState;
struct RefMesh;
struct SimParams;

// Soft attachment at a body-local material point. The target may rotate around
// a prescribed world-space axis and translate by a smooth world-space ramp.
// Zero angular velocity and zero target translation make it stationary.
// The historically named scalar angular_velocity_z is the angular speed in
// radians per second about rotation_axis. rotation_axis defaults to +Z, so
// legacy Z-only pins and Example18 are unchanged.
struct RigidPin {
    int body = -1;
    Vec3 local_position = Vec3::Zero();
    Vec3 initial_target = Vec3::Zero();
    Vec3 rotation_center = Vec3::Zero();
    double angular_velocity_z = 0.0;
    Vec3 rotation_axis = Vec3::UnitZ();
    // Applied after rotation, so the target and its rotation center drift
    // together. A zero displacement preserves the legacy target exactly.
    Vec3 target_translation = Vec3::Zero();
    double translation_start_time = 0.0;
    double translation_duration = 0.0;
    // Optional C2 speed ramp from rest to angular_velocity_z. Zero retains
    // the existing angle law; translation is composed after this rotation.
    double angular_velocity_ramp_duration = 0.0;
};

// Label controlling which generalized coordinates are solved for. Disabled
// coordinates stay at their previous-step values and contribute reaction
// forces rather than residual terms.
enum class RigidBodyUpdateMode : unsigned char {
    TranslationAndOrientation,
    TranslationOnly,
    OrientationOnly,
    None,
    WorldZRotationOnly, // Fixed COM and one free hinge angle about world +Z.
};

constexpr bool updates_rigid_translation(RigidBodyUpdateMode mode) {
    return mode == RigidBodyUpdateMode::TranslationAndOrientation
        || mode == RigidBodyUpdateMode::TranslationOnly;
}

constexpr bool updates_rigid_orientation(RigidBodyUpdateMode mode) {
    return mode == RigidBodyUpdateMode::TranslationAndOrientation
        || mode == RigidBodyUpdateMode::OrientationOnly
        || mode == RigidBodyUpdateMode::WorldZRotationOnly;
}

inline Vec3 allowed_rigid_spin(RigidBodyUpdateMode mode, const Vec3& omega) {
    if (mode == RigidBodyUpdateMode::WorldZRotationOnly)
        return Vec3(0.0, 0.0, omega.z());
    return updates_rigid_orientation(mode) ? omega : Vec3::Zero();
}

// Gradient and Hessian blocks of an energy in rigid COM and omega coordinates.
struct RigidEnergyDerivatives {
    Vec3 translation_gradient;
    Vec3 orientation_gradient;
    Mat33 translation_translation_hessian;
    Mat33 translation_orientation_hessian;
    Mat33 orientation_orientation_hessian;

    RigidEnergyDerivatives() : translation_gradient(Vec3::Zero()), orientation_gradient(Vec3::Zero()), translation_translation_hessian(Mat33::Zero()), translation_orientation_hessian(Mat33::Zero()), orientation_orientation_hessian(Mat33::Zero()) {}
};

// Quaternion exponential E(omega) = exp((dt / 2) * omega) and derivatives
Vec4 exp(const Vec3& omega, double dt);
Mat43 dexp_domega(const Vec3& omega, double dt);
std::array<Mat33, 4> d2exp_domega2(const Vec3& omega, double dt);

// Directly evaluate q(omega) = E(omega) * q0 and its Jacobian
Vec4 quaternion_from_angular_velocity(const Vec4& q0, const Vec3& omega, double dt);
Mat43 dq_domega(const Vec4& q0, const Vec3& omega, double dt);
std::array<Mat33, 4> d2q_domega2(const Vec4& q0, const Vec3& omega, double dt);

// Per-body quaternion data shared by every rigid node at a fixed omega iterate.
// Set with_second_derivatives only for orientation-Hessian assembly.
struct QuaternionOmegaKinematics {
    Vec4 orientation;
    Mat43 orientation_jacobian;
    std::array<Mat33, 4> orientation_hessians;
    bool has_second_derivatives = false;
};

QuaternionOmegaKinematics quaternion_omega_kinematics(const Vec4& q0, const Vec3& omega, double dt, bool with_second_derivatives = false);

// Fixed rotational predictor R(q_n) + dt R_dot_n. It depends only on the
// previous-step rigid state and can be shared by every candidate omega in one
// nonlinear solve.
Mat33 rigid_rotation_predictor(const Vec4& q_n, const Vec3& omega_n, double dt);

// Follow the relative arc encoded by the signs of q_current and q_target,
// without replacing it by the equivalent shortest arc. This can distinguish,
// for example, +270 degrees from -90 degrees, but an exact (or numerically
// indistinguishable) 360-degree arc is underdetermined by its endpoints.
Vec4 interpolate_orientation_full_arc(const Vec4& q_current, const Vec4& q_target, double alpha);

// Recover the angular velocity from the relative arc encoded by q and q_n
// without changing quaternion signs or selecting the shortest branch.
Vec3 angular_velocity_from_orientation_full_arc(const Vec4& q, const Vec4& q_n, double dt);

// X_centered is a fixed body-space position measured from the center of mass.
// Direct transforms using an already-evaluated orientation quaternion.
Vec3 world_space_position(const Vec3& X, const Vec3& x_com, const Vec4& orientation);
Vec3 material_space_position(const Vec3& x, const Vec3& x_com, const Vec4& orientation);

// x = x_com + vec(q * (0, X_centered) * q^*) with q(omega) = E(omega, dt) * q0.
// X_centered = vec(q^* * (0, x - x_com) * q) with q(omega) = E(omega, dt) * q0.
Vec3 world_space_position(const Vec3& X_centered, const Vec3& x_com, const Vec4& q0, const Vec3& omega, double dt);
Vec3 material_space_position(const Vec3& x, const Vec3& x_com, const Vec4& q0, const Vec3& omega, double dt);

// Node Jacobian and coordinate Hessians with respect to quaternion coordinates
Mat34 dx_dq(const Vec3& X_centered, const Vec4& quat);
std::array<Mat44, 3> d2x_dq2(const Vec3& X_centered);

// Precompute I_hat = sum_p m_p R_p R_p^T once for each rigid body.
// R_p[p] = X_p - X_com is the fixed body-reference COM offset of point p.
Mat33 body_second_moment(const std::vector<double>& masses, const std::vector<Vec3>& R_p);

// Register one rigid body from its particles' world-space positions. The
// particles are appended to state.deformed_positions and receive equal mass
// totaling total_mass.
// The input orientation and omega use the scalar-first quaternion and
// world-space angular-velocity conventions used by this file. Returns the
// newly assigned rigid-body index.
int create_rigid_body(
    const std::vector<Vec3>& x, const Vec3& v_com_input,
    const Vec4& orientation_input, const Vec3& omega_input,
    double total_mass, RefMesh& ref_mesh, DeformedState& state,
    RigidBodyUpdateMode update_mode =
        RigidBodyUpdateMode::TranslationAndOrientation);

// Rigid-body inertial incremental potential aggregated with I_hat.
// The candidate quaternion is q(omega) = exp((dt / 2) * omega) * q_n.
// The fixed predictor reconstructs q_nm1 = exp((-dt / 2) * omega_n) * q_n internally.
double incremental_potential_energy(const Vec3& x_com, const Vec3& omega, const Vec3& x_com_n, const Vec3& v_com_n, const Vec4& q_n, const Vec3& omega_n, double dt, double total_mass, const Mat33& I_hat);

Vec3 inertia_translation_gradient(const Vec3& x_com, const Vec3& x_com_n, const Vec3& v_com_n, double dt, double total_mass);

Mat33 inertia_translation_hessian(double total_mass);

// Exact gradient-only path for residual evaluation
Vec3 inertia_rotation_gradient(const Vec3& omega, const Vec4& q_n, const Vec3& omega_n, double dt, const Mat33& I_hat, const QuaternionOmegaKinematics* kinematics = nullptr, const Mat33* rotation_predictor = nullptr);

// Exact gradient and Hessian of the rotational inertial term with respect to omega.
std::pair<Vec3, Mat33> inertia_rotation_gradient_hessian(const Vec3& omega, const Vec4& q_n, const Vec3& omega_n, double dt, const Mat33& I_hat, const QuaternionOmegaKinematics* kinematics = nullptr, const Mat33* rotation_predictor = nullptr);

// Exact omega-coordinate derivatives of x(t, omega) = t + R(q(omega)) X_centered
Mat33 dx_domega(const Vec3& X_centered, const QuaternionOmegaKinematics& kinematics);
std::array<Mat33, 3> d2x_domega2(const Vec3& X_centered, const QuaternionOmegaKinematics& kinematics);

// Per-node translation and angular-velocity gradient contributions.
Vec3 rigid_node_translation_gradient(const Vec3& gx);
Vec3 rigid_node_omega_gradient(const Vec3& gx, const Mat33& dx_domega);

// Per-node translation and angular-velocity Hessian contributions.
Mat33 rigid_node_translation_hessian(const Mat33& Hx);
Mat33 rigid_node_omega_hessian(const Vec3& gx, const Mat33& Hx, const Mat33& dx_domega, const std::array<Mat33, 3>& d2x_domega2);

Vec3 rigid_pin_target_position(const RigidPin& pin, double time);

// Derivatives of dt^2 kpin/2 ||t + R(q(omega)) X - target||^2.
// Springs act on generalized rigid coordinates, including virtual material
// points which need not coincide with surface mesh vertices.
RigidEnergyDerivatives rigid_pin_derivatives(
    int body, const Vec3& center, const Vec4& q_n, const Vec3& omega,
    const SimParams& params, double dt,
    const QuaternionOmegaKinematics* supplied_kinematics = nullptr,
    bool with_orientation_hessian = false);

Vec3 gravitational_potential_gradient(const double total_mass, const double gravity, const double dt);
