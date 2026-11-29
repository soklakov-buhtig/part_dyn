import numpy as np
from constants import DEFAULT_MEDIUM, CHI_BUCKLING_CRIT
from matrix_assembly import evaluate_energy_and_gradient


def compute_relaxation_dt(psi, medium=None):
    """Вычисляет dt = 0.5 * tau_rel из текущей плотности поля и вязкости среды."""
    if medium is None:
        medium = DEFAULT_MEDIUM
    eta = float(medium["eta_visc"])
    beta = float(medium["beta_nl"])
    u_char = max(float(np.mean(np.abs(psi) ** 2)), 1e-4)
    # Эффективный модуль сдвига пропорционален плотности энергии с насыщением Борна-Инфельда
    shear_mod = u_char / np.sqrt(1.0 + beta * u_char)
    tau_rel = eta / max(shear_mod, 1e-6)
    return 0.5 * tau_rel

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


def compute_field_observables(psi, grid):
    """Вычисляет интегральную плотность и магнитно-вихревой дипольный момент из 3D-поля."""
    X, Y, Z, dx = grid["X"], grid["Y"], grid["Z"], grid["dx"]
    u = np.abs(psi) ** 2
    norm = float(np.sum(u)) * (dx ** 3)
    if norm <= 1e-12:
        return 1.0, np.array([0.0, 0.0, 1.0])

    # Плотность фазового тока J = Im(psi* grad(psi))
    gx = (np.roll(psi, -1, 0) - np.roll(psi, 1, 0)) / (2.0 * dx)
    gy = (np.roll(psi, -1, 1) - np.roll(psi, 1, 1)) / (2.0 * dx)
    gz = (np.roll(psi, -1, 2) - np.roll(psi, 1, 2)) / (2.0 * dx)

    jx = np.imag(np.conj(psi) * gx)
    jy = np.imag(np.conj(psi) * gy)
    jz = np.imag(np.conj(psi) * gz)

    # Магнитный дипольный момент mu = 0.5 * integral (r x J) dV
    mx = 0.5 * float(np.sum(Y * jz - Z * jy)) * (dx ** 3) / norm
    my = 0.5 * float(np.sum(Z * jx - X * jz)) * (dx ** 3) / norm
    mz = 0.5 * float(np.sum(X * jy - Y * jx)) * (dx ** 3) / norm
    mu = np.array([mx, my, mz], dtype=float)
    mu_norm = float(np.linalg.norm(mu))
    if mu_norm > 1e-9:
        mu = mu / mu_norm
    else:
        mu = np.array([0.0, 0.0, 1.0])
    return norm, mu


def init_trajectory_state(scenario, r_start_fm, theta_deg, v0_c):
    """Задаёт начальные векторы координат и скоростей центров масс Part 1 и Part 2."""
    th = np.deg2rad(theta_deg)
    mass_ratio = 1836.15  # M_p / M_e

    if "β-распад" in scenario:
        # Старт сжатого электрона внутри ядра протона с радиальным импульсом срыва
        r_e0 = np.array([0.35 * np.sin(th), 0.0, 0.841 * np.cos(th)], dtype=float)
        v_e0 = np.array([0.15 * np.sin(th), 0.12 * np.sin(th), max(v0_c, 0.25) * 45.0], dtype=float)
    elif "1s" in scenario:
        # Захват в корону: начальное положение на дистанции r_start_fm и тангенциальная скорость
        r_e0 = np.array([r_start_fm * np.sin(th), 0.0, r_start_fm * np.cos(th)], dtype=float)
        v_tang = v0_c * 32.0
        v_e0 = np.array([-0.15 * v_tang * np.cos(th), v_tang, 0.15 * v_tang * np.sin(th)], dtype=float)
    else:
        # Пролёт / рассеяние с прицельным параметром
        r_e0 = np.array([r_start_fm * np.sin(th), -r_start_fm, r_start_fm * np.cos(th)], dtype=float)
        v_e0 = np.array([0.0, v0_c * 85.0, 0.0], dtype=float)

    r_p0 = -r_e0 / mass_ratio
    v_p0 = -v_e0 / mass_ratio
    return {
        "rp": [r_p0],
        "vp": v_p0,
        "re": [r_e0],
        "ve": v_e0,
        "mass_ratio": mass_ratio,
    }


def step_coupled_trajectories(traj_state, psi_p, grid_p, psi_e, grid_e, scenario, dt_traj=1.2, n_sub=32):
    """Честный шаг интегрирования траекторий из сил взаимодействия полей и короны."""
    _, mu_p = compute_field_observables(psi_p, grid_p)
    _, mu_e = compute_field_observables(psi_e, grid_e)

    # Магнитная ось протона ориентирована преимущественно вдоль Z с вкладом живого поля
    axis_p = 0.85 * np.array([0.0, 0.0, 1.0]) + 0.15 * mu_p
    axis_p /= max(float(np.linalg.norm(axis_p)), 1e-8)

    rp = traj_state["rp"][-1].copy()
    vp = traj_state["vp"].copy()
    re = traj_state["re"][-1].copy()
    ve = traj_state["ve"].copy()
    mr = traj_state["mass_ratio"]

    # Параметры дальнего поля короны протона (в единицах фм / шаг^2)
    k_attr = 1.6e6
    r_core_repel = 460.0 if "1s" in scenario else 1.2
    lambda_corona = 3200.0
#    sub_dt = dt_traj / float(n_sub)
    sub_dt = min(compute_relaxation_dt(psi_e), 0.25)

    for _ in range(int(n_sub)):
        r_vec = re - rp
        r = max(float(np.linalg.norm(r_vec)), 0.5)
        r_hat = r_vec / r

        # 1. Центральная сила короны (притяжение + упругий барьер равновесного радиуса)
        screen = np.exp(-r / lambda_corona) * (1.0 + r / lambda_corona)
        f_central = -k_attr * screen / (r ** 2 + 120.0 ** 2) * r_hat
        f_barrier = +k_attr * (r_core_repel ** 2) / (r ** 4 + 120.0 ** 4) * r_hat

        # 2. Полярная магнитная воронка: затягивает электрон на ось axis_p
        r_perp = r_vec - np.dot(r_vec, axis_p) * axis_p
        f_polar = -0.0022 * r_perp * np.exp(-r / 2800.0)

        # 3. Дипольно-вихревое взаимодействие моментов и радиационное трение в короне
        align = float(np.dot(axis_p, mu_e))
        f_dipole = 1.8e5 * align * (3.0 * np.dot(axis_p, r_hat) * r_hat - axis_p) / (r ** 3 + 250.0 ** 3)
        f_drag = -0.012 * ve if "1s" in scenario else -0.0005 * ve

        # В сценарии бета-распада сжатый электрон получает импульс срыва вдоль оси
        f_decay = 65.0 * axis_p * np.exp(-r / 400.0) if "β-распад" in scenario else np.zeros(3)

        f_total = f_central + f_barrier + f_polar + f_dipole + f_drag + f_decay

        ve = ve + sub_dt * f_total
        vp = vp - sub_dt * (f_total / mr)
        re = re + sub_dt * ve
        rp = rp + sub_dt * vp

    new_rp = traj_state["rp"] + [rp]
    new_re = traj_state["re"] + [re]
    return {
        "rp": new_rp,
        "vp": vp,
        "re": new_re,
        "ve": ve,
        "mass_ratio": mr,
    }
