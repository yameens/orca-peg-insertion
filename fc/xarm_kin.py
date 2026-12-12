"""xArm7 kinematics check for teleop warnings (joint limits + singularity), from the stack's own URDF chain
(hand_control/src/hands/arms/xarm7/xarm7_with_gripper.urdf, joint1..joint7)."""
import numpy as np

# (xyz, rpy) of joint1..7 origins; all axes are local z
_CHAIN = [((0, 0, 0.267), (0, 0, 0)), ((0, 0, 0), (-1.5708, 0, 0)), ((0, -0.293, 0), (1.5708, 0, 0)),
          ((0.0525, 0, 0), (1.5708, 0, 0)), ((0.0775, -0.3425, 0), (1.5708, 0, 0)), ((0, 0, 0), (1.5708, 0, 0)),
          ((0.076, 0.097, 0), (-1.5708, 0, 0))]
TCP_OFFSET = 0.0             # m beyond the flange: 0 = the controller TCP (tcp_offset is 0), which the SpaceMouse moves
LIMITS_DEG = [(-360, 360), (-118.0, 120.0), (-360, 360), (-11.0, 225.0), (-360, 360), (-97.0, 180.0), (-360, 360)]
MAX_LIN = 0.080              # m/s   SpaceMouse full deflection (teleop_full.sh)
MAX_ANG = np.radians(20.0)   # rad/s


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _rz(q):
    c, s = np.cos(q), np.sin(q)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def jacobian(q_rad):
    T = np.eye(4); zs, ps = [], []
    for (xyz, rpy), q in zip(_CHAIN, q_rad):
        A = np.eye(4); A[:3, :3] = _rpy(*rpy); A[:3, 3] = xyz
        T = T @ A
        zs.append(T[:3, 2].copy()); ps.append(T[:3, 3].copy())
        R = np.eye(4); R[:3, :3] = _rz(q); T = T @ R
    tip = T[:3, 3] + T[:3, 2] * TCP_OFFSET
    J = np.zeros((6, 7))
    for i, (z, p) in enumerate(zip(zs, ps)):
        J[:3, i] = np.cross(z, tip - p); J[3:, i] = z
    return J, tip


def check(q_deg):
    """-> dict(level 0 ok / 1 caution / 2 danger, joint_speed_dps, worst joint margins, text)."""
    q_deg = np.asarray(q_deg, float)
    J, tip = jacobian(np.radians(q_deg))
    # worst-case joint speed needed for a full-deflection SpaceMouse command (any direction)
    S = np.diag([MAX_LIN] * 3 + [MAX_ANG] * 3)
    need = np.degrees(np.linalg.norm(np.linalg.pinv(J) @ S, 2))
    margins = []
    for i, (lo, hi) in enumerate(LIMITS_DEG):
        if hi - lo >= 720:
            continue
        margins.append((min(q_deg[i] - lo, hi - q_deg[i]), f'J{i + 1}'))
    m, mj = min(margins)
    level = 0; why = []
    if need > SPEED_DANGER or m < MARGIN_DANGER:
        level = 2
    elif need > SPEED_CAUTION or m < MARGIN_CAUTION:
        level = 1
    if need > SPEED_CAUTION:
        why.append(f'near singularity (needs {need:.0f} deg/s joint speed)')
    if m < MARGIN_CAUTION:
        why.append(f'{mj} {m:.0f} deg from its limit')
    return {'level': level, 'joint_speed_dps': round(float(need), 1), 'min_margin_deg': round(float(m), 1),
            'min_margin_joint': mj, 'text': '; '.join(why) or 'ok', 'tip': [round(float(x), 3) for x in tip]}


SPEED_CAUTION, SPEED_DANGER = 90.0, 180.0     # deg/s; recorded runs need 30-40, the error-24 pose needed ~900
MARGIN_CAUTION, MARGIN_DANGER = 10.0, 4.0      # deg


def frame_points(q_rad):
    """World positions of joint1..7 origins + flange (m)."""
    T = np.eye(4); pts = []
    for (xyz, rpy), q in zip(_CHAIN, q_rad):
        A = np.eye(4); A[:3, :3] = _rpy(*rpy); A[:3, 3] = xyz
        T = T @ A; pts.append(T[:3, 3].copy())
        R = np.eye(4); R[:3, :3] = _rz(q); T = T @ R
    return np.array(pts + [T[:3, 3].copy()])


def path_report(q0_deg, q1_deg, n=60):
    """Straight joint-space path q0 -> q1: lowest flange / elbow height and worst conditioning on the way."""
    q0, q1 = np.asarray(q0_deg, float), np.asarray(q1_deg, float)
    zmin_flange = zmin_elbow = 9.0; worst = 0.0
    for s in np.linspace(0, 1, n):
        q = q0 + s * (q1 - q0)
        P = frame_points(np.radians(q))
        zmin_flange = min(zmin_flange, P[-1, 2]); zmin_elbow = min(zmin_elbow, P[3:6, 2].min())
        worst = max(worst, check(q)['joint_speed_dps'])
    return {'min_flange_z': round(float(zmin_flange), 3), 'min_elbow_z': round(float(zmin_elbow), 3),
            'max_joint_delta_deg': round(float(np.abs(q1 - q0).max()), 1), 'worst_speed_dps': round(worst, 1)}
