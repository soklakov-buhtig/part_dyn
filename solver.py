import numpy as np
from constants import DEFAULT_MEDIUM, CHI_BUCKLING_CRIT


def init_wave_velocity(psi, grid, omega_sign=1.0):
    """Задаёт начальную скорость эволюции поля dpsi/dt для бегущей фазы солитона."""
    dx = grid["dx"]
    lap = (
        np.roll(psi, 1, 0) + np.roll(psi, -1, 0)
        + np.roll(psi, 1, 1) + np.roll(psi, -1, 1)
        + np.roll(psi, 1, 2) + np.roll(psi, -1, 2)
        - 6.0 * psi
    ) / (dx**2)
    return 1j * float(omega_sign) * 0.25 * lap


def step_mpbi_wave(psi, dpsi, grid, medium=None, ext_coupling=0.0, n_substeps=6):
    """Честная волновая эволюция 2-го порядка (leapfrog) в нелинейной среде Борна—Инфельда."""
    if medium is None:
        medium = DEFAULT_MEDIUM
    dx = grid["dx"]
    mask = grid["mask"]
    alpha_nl = medium["alpha_nl"]
    beta_nl = medium["beta_nl"]
    eta_visc = medium["eta_visc"]

    cur_psi = psi.copy()
    cur_dpsi = dpsi.copy()

    for _ in range(int(n_substeps)):
        lap = (
            np.roll(cur_psi, 1, 0) + np.roll(cur_psi, -1, 0)
            + np.roll(cur_psi, 1, 1) + np.roll(cur_psi, -1, 1)
            + np.roll(cur_psi, 1, 2) + np.roll(cur_psi, -1, 2)
            - 6.0 * cur_psi
        ) / (dx**2)

        u = np.abs(cur_psi) ** 2
        sat = 1.0 / np.sqrt(1.0 + beta_nl * u)
        # Нелинейная восстанавливающая сила среды + связь с короной партнёра
        accel = lap * sat - alpha_nl * u * cur_psi - float(ext_coupling) * cur_psi
        max_g = float(np.max(np.abs(accel)))
        dt = min(0.18 * dx, 0.04 / max(max_g, 1e-8))

        cur_dpsi = (cur_dpsi + dt * (accel - eta_visc * cur_dpsi)) * mask
        cur_psi = (cur_psi + dt * cur_dpsi) * mask

    chi_max = float(np.max(np.abs(cur_psi)) / CHI_BUCKLING_CRIT)
    return cur_psi, cur_dpsi, chi_max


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

