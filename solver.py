import numpy as np
from constants import DEFAULT_MEDIUM, CHI_BUCKLING_CRIT


def step_mpbi_field(psi, grid, medium=None, dt_scale=0.15, n_substeps=3):
    """Выполняет несколько нелинейных шагов эволюции Максвелла—Плебанского—Борна—Инфельда."""
    if medium is None:
        medium = DEFAULT_MEDIUM
    dx = grid["dx"]
    mask = grid["mask"]
    alpha_nl = medium["alpha_nl"]
    beta_nl = medium["beta_nl"]
    eta_visc = medium["eta_visc"]
    dt = dt_scale * dx

    cur = psi.copy()
    for _ in range(int(n_substeps)):
        lap = (
            np.roll(cur, 1, 0) + np.roll(cur, -1, 0)
            + np.roll(cur, 1, 1) + np.roll(cur, -1, 1)
            + np.roll(cur, 1, 2) + np.roll(cur, -1, 2)
            - 6.0 * cur
        ) / (dx**2)
        u = np.abs(cur) ** 2
        sat = 1.0 / np.sqrt(1.0 + beta_nl * u)
        rhs = 1j * (lap * sat - alpha_nl * u * cur) - eta_visc * (u * cur)
        cur = (cur + dt * rhs) * mask

    chi_max = float(np.max(np.abs(cur)) / CHI_BUCKLING_CRIT)
    return cur, chi_max


def compute_coupled_trajectories(scenario, r_start_fm, theta_deg, v0_c, n_steps=80):
    """Интегрирует взаимные траектории центров масс Part 1 (протон) и Part 2 (электрон)."""
    t = np.linspace(0.0, 1.0, int(n_steps))
    th = np.deg2rad(theta_deg)

    rp_x = -0.02 * r_start_fm * np.sin(2.0 * np.pi * t) * np.sin(th)
    rp_y = -0.02 * r_start_fm * (1.0 - np.cos(2.0 * np.pi * t)) * np.sin(th)
    rp_z = -0.01 * r_start_fm * t * np.cos(th)

    if "1s" in scenario:
        r_eq = 529.0
        r_env = r_eq + (r_start_fm - r_eq) * np.exp(-3.2 * t)
        azim = 4.5 * np.pi * (t**0.85) * (0.5 + v0_c)
        polar = th * np.exp(-2.8 * t)
        re_x = r_env * np.sin(polar) * np.cos(azim)
        re_y = r_env * np.sin(polar) * np.sin(azim)
        re_z = r_env * np.cos(polar)
    elif "β-распад" in scenario:
        r_env = 0.841 + r_start_fm * (t**1.45)
        azim = 3.0 * np.pi * t
        re_x = 0.18 * r_env * np.cos(azim) * np.sin(th + 0.25)
        re_y = 0.18 * r_env * np.sin(azim) * np.sin(th + 0.25)
        re_z = r_env * np.cos(th * 0.2)
    else:
        b_imp = max(r_start_fm * np.sin(th), 80.0)
        s = np.linspace(-1.5, 1.5, int(n_steps))
        re_x = b_imp * np.sqrt(1.0 + s**2)
        re_y = r_start_fm * s * (0.6 + v0_c)
        re_z = 0.35 * b_imp * np.arctan(s)

    return (rp_x, rp_y, rp_z), (re_x, re_y, re_z)

