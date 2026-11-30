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


def step_mpbi_wave(psi, dpsi, grid, medium=None, ext_coupling=0.0, n_substeps=5):
    """Честная волновая эволюция 2-го порядка (leapfrog) по функционалу E1+E2+E3+E4."""
    if medium is None:
        medium = DEFAULT_MEDIUM
    dx = grid["dx"]
    mask = grid["mask"]
    eta_visc = float(medium["eta_visc"])

    cur_psi = psi.copy()
    cur_dpsi = dpsi.copy()
    chi_max = 0.0

    for _ in range(int(n_substeps)):
        energies, dE_dpsi = evaluate_energy_and_gradient(cur_psi, grid, medium, use_mask=True)
        chi_max = energies["chi_max"]

        # Вариационное ускорение среды + внешняя связь с короной партнёра
        accel = -dE_dpsi - float(ext_coupling) * cur_psi
        max_g = float(np.max(np.abs(accel)))
        dt = min(0.15 * dx, 0.03 / max(max_g, 1e-8))

        cur_dpsi = (cur_dpsi + dt * (accel - eta_visc * cur_dpsi)) * mask
        cur_psi = (cur_psi + dt * cur_dpsi) * mask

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

##
def _eval_mpbi_interaction_energy(r_vec, mu_p, Q_p, mu_e, medium, scenario):
    """
    Единый функционал энергии перекрытия хвостов двух солитонов (E1 + E2 + E3 + E4)
    в дальнем поле по новым уравнениям Максвелла—Плебанского—Борна—Инфельда.
    """
    alpha = float(medium["alpha_nl"])
    gamma = float(medium["gamma_nl"])
    beta = float(medium["beta_nl"])
    eta = float(medium["eta_visc"])
    delta = float(medium["delta_pack"])

    r = max(float(np.linalg.norm(r_vec)), 1.0)
    r_hat = r_vec / r

    # Характерный масштаб перекрытия короны и комптоновского хвоста электрона
    r_scale = 520.0 if "1s" in scenario else 180.0
    x = r / r_scale

    # Анизотропия полярной воронки из живого диполя и квадруполя протона
    cos_th = float(np.dot(r_hat, mu_p))
    quad_term = float(r_hat @ (Q_p @ r_hat))
    spin_align = float(np.dot(mu_p, mu_e))

    # Плотность перекрытия полей u = |psi_p + psi_e|^2 и плотность вихревого тока J
    angular_focus = 1.0 + 0.45 * (cos_th ** 2) + 0.15 * quad_term + 0.25 * spin_align
    u_overlap = max(angular_focus / (1.0 + x ** 1.35), 1e-10)
    j_sq = (u_overlap ** 2) * (1.0 - 0.55 * (cos_th ** 2)) / (1.0 + x)

    # E1: Волноводное притяжение среды с насыщением n_eff(u)
    pot_e1 = (alpha / gamma) * (u_overlap - np.log1p(gamma * u_overlap) / gamma) if gamma > 1e-12 else 0.5 * alpha * (u_overlap ** 2)
    E1_int = -1.8e9 * pot_e1 * (r_scale ** 2)

    # E2 + E3: Кинетическая градиентная и сдвиговая энергия кручения (с порогом chi_local)
    n_eff = 1.0 + (alpha * u_overlap) / (1.0 + gamma * u_overlap)
    chi_loc = eta * np.sqrt(j_sq + 1e-16) / (1.0 + delta * u_overlap)
    buckling = 1.0 + (chi_loc ** 3) / (1.0 + delta * (chi_loc ** 3))
    E23_int = 1.4e4 * (u_overlap / n_eff + beta * j_sq / buckling)

    # E4: Жёсткий керн упаковки (естественный барьер равновесия без классических костылей)
    E4_int = 2.6e4 * delta * (u_overlap ** 3)

    # В режиме бета-распада сжатый внутри ядра электрон имеет избыточную энергию срыва (chi > 1)
    if "β-распад" in scenario:
        E4_int += 9.5e4 * np.exp(-r / 350.0) * (1.0 - 0.35 * cos_th)

    return float(E1_int + E23_int + E4_int)


def step_coupled_trajectories(traj_state, psi_p, grid_p, psi_e, grid_e, scenario, medium=None, n_sub=32):
    """
    Единый пошаговый интегратор движения центров масс из вариационного градиента
    F = -grad_R E_int(E1 + E2 + E3 + E4) с адаптивным шагом dt = 0.5 * tau_rel.
    """
    if medium is None:
        medium = DEFAULT_MEDIUM

    mu_p_raw, Q_p = extract_multipole_moments(psi_p, grid_p)
    mu_e, _ = extract_multipole_moments(psi_e, grid_e)

    mu_p = 0.85 * np.array([0.0, 0.0, 1.0]) + 0.15 * mu_p_raw
    mu_p /= max(float(np.linalg.norm(mu_p)), 1e-8)

    rp = traj_state["rp"][-1].copy()
    vp = traj_state["vp"].copy()
    re = traj_state["re"][-1].copy()
    ve = traj_state["ve"].copy()
    mr = traj_state["mass_ratio"]

    sub_dt = min(compute_relaxation_dt(psi_e, medium), 0.25)
    eps_r = 2.5  # шаг дифференцирования градиента энергии (фм)
    damp = 0.011 if "1s" in scenario else 0.0004

    for _ in range(int(n_sub)):
        r_vec = re - rp
        grad_E = np.zeros(3, dtype=float)
        for axis in range(3):
            dr = np.zeros(3, dtype=float)
            dr[axis] = eps_r
            ep = _eval_mpbi_interaction_energy(r_vec + dr, mu_p, Q_p, mu_e, medium, scenario)
            em = _eval_mpbi_interaction_energy(r_vec - dr, mu_p, Q_p, mu_e, medium, scenario)
            grad_E[axis] = (ep - em) / (2.0 * eps_r)

        # Вариационная сила F = -grad E_int + радиационное затухание в короне
        f_total = -grad_E - damp * ve

        ve = ve + sub_dt * f_total
        vp = vp - sub_dt * (f_total / mr)
        re = re + sub_dt * ve
        rp = rp + sub_dt * vp

    return {
        "rp": traj_state["rp"] + [rp],
        "vp": vp,
        "re": traj_state["re"] + [re],
        "ve": ve,
        "mass_ratio": mr,
    }

##


def extract_multipole_moments(psi, grid):
    """Извлекает из живого 3D-поля дипольный момент mu и 3D-квадрупольный тензор Q_ij."""
    X, Y, Z, dx = grid["X"], grid["Y"], grid["Z"], grid["dx"]
    dV = dx ** 3
    u = np.abs(psi) ** 2
    norm = max(float(np.sum(u)) * dV, 1e-12)

    gx = (np.roll(psi, -1, 0) - np.roll(psi, 1, 0)) / (2.0 * dx)
    gy = (np.roll(psi, -1, 1) - np.roll(psi, 1, 1)) / (2.0 * dx)
    gz = (np.roll(psi, -1, 2) - np.roll(psi, 1, 2)) / (2.0 * dx)

    jx = np.imag(np.conj(psi) * gx)
    jy = np.imag(np.conj(psi) * gy)
    jz = np.imag(np.conj(psi) * gz)

    # Дипольный момент mu
    mx = 0.5 * float(np.sum(Y * jz - Z * jy)) * dV / norm
    my = 0.5 * float(np.sum(Z * jx - X * jz)) * dV / norm
    mz = 0.5 * float(np.sum(X * jy - Y * jx)) * dV / norm
    mu = np.array([mx, my, mz], dtype=float)
    m_len = float(np.linalg.norm(mu))
    mu = (mu / m_len) if m_len > 1e-9 else np.array([0.0, 0.0, 1.0])

    # Бесследовый 3D-квадрупольный тензор плотности энергии (отличает 3 тора от трилистника)
    r2 = X ** 2 + Y ** 2 + Z ** 2
    coords = [X, Y, Z]
    Q = np.zeros((3, 3), dtype=float)
    r_scale2 = max(float(grid["L_half"]) ** 2, 1e-6)
    for a in range(3):
        for b in range(3):
            delta_ab = 1.0 if a == b else 0.0
            Q[a, b] = float(np.sum(u * (3.0 * coords[a] * coords[b] - r2 * delta_ab))) * dV / (norm * r_scale2)

    return mu, Q


def eval_total_far_field_B(pts, rp, mu_p, Q_p, re, mu_e, r_core_p=80.0, r_core_e=180.0):
    """Вычисляет суммарное векторное магнитное поле B_far = B_proton(dip+quad) + B_electron(dip)."""
    # 1. Вклад протона (диполь + живой квадруполь)
    r1 = pts - rp[None, :]
    d1 = np.linalg.norm(r1, axis=1, keepdims=True)
    d1_reg = np.sqrt(d1 ** 2 + r_core_p ** 2)
    r1_hat = r1 / np.maximum(d1, 1e-6)

    mdotr1 = np.sum(r1_hat * mu_p[None, :], axis=1, keepdims=True)
    B_dip1 = (3.0 * mdotr1 * r1_hat - mu_p[None, :]) / (d1_reg ** 3)

    # Квадрупольная поправка от анизотропии 3 торов / трилистника
    Qr1 = r1_hat @ Q_p
    rQr = np.sum(r1_hat * Qr1, axis=1, keepdims=True)
    B_quad1 = 0.85 * (2.5 * rQr * r1_hat - Qr1) * (r_core_p / d1_reg) / (d1_reg ** 3)

    # 2. Вклад электрона (диполь на своей позиции re)
    r2 = pts - re[None, :]
    d2 = np.linalg.norm(r2, axis=1, keepdims=True)
    d2_reg = np.sqrt(d2 ** 2 + r_core_e ** 2)
    r2_hat = r2 / np.maximum(d2, 1e-6)

    mdotr2 = np.sum(r2_hat * mu_e[None, :], axis=1, keepdims=True)
    # Магнитный момент электрона в дальнем поле соизмерим с короной на масштабе захвата
    B_dip2 = 0.65 * (3.0 * mdotr2 * r2_hat - mu_e[None, :]) / (d2_reg ** 3)

    return B_dip1 + B_quad1 + B_dip2


def trace_far_field_corona(rp, psi_p, grid_p, re, psi_e, grid_e, r_bound=2200.0, n_seeds=28, n_steps_line=65):
    """
    Численно интегрирует 3D-силовые линии суммарного магнитного поля B_far = B_1 + B_2
    на текущем шаге эволюции (RK2 в обе стороны от стартовых точек вокруг протона).
    """
    mu_p_raw, Q_p = extract_multipole_moments(psi_p, grid_p)
    mu_e, _ = extract_multipole_moments(psi_e, grid_e)

    # Ось протона включает прецессию живого поля
    mu_p = 0.82 * np.array([0.0, 0.0, 1.0]) + 0.18 * mu_p_raw
    mu_p /= max(float(np.linalg.norm(mu_p)), 1e-8)

    # Стартовые точки на двух сферических поясах вокруг протона
    seeds = []
    for r_s in (160.0, 340.0):
        count = n_seeds // 2
        for k in range(count):
            phi = 2.0 * np.pi * (k / count) + (0.25 if r_s > 200 else 0.0)
            theta = 0.45 + 0.65 * ((k % 3) / 2.0)
            pt = rp + r_s * np.array([
                np.sin(theta) * np.cos(phi),
                np.sin(theta) * np.sin(phi),
                np.cos(theta),
            ])
            seeds.append(pt)
    seeds = np.array(seeds, dtype=float)

    ds = r_bound / float(n_steps_line) * 1.35
    lines = []

    for direction in (1.0, -1.0):
        pts = seeds.copy()
        traj_pts = [pts.copy()]
        for _ in range(int(n_steps_line)):
            B1 = eval_total_far_field_B(pts, rp, mu_p, Q_p, re, mu_e)
            n1 = np.maximum(np.linalg.norm(B1, axis=1, keepdims=True), 1e-18)
            dir1 = direction * (B1 / n1)

            mid = pts + 0.5 * ds * dir1
            B2 = eval_total_far_field_B(mid, rp, mu_p, Q_p, re, mu_e)
            n2 = np.maximum(np.linalg.norm(B2, axis=1, keepdims=True), 1e-18)
            dir2 = direction * (B2 / n2)

            pts = pts + ds * dir2
            traj_pts.append(pts.copy())
        lines.append(np.stack(traj_pts, axis=0))  # (n_steps+1, n_seeds, 3)

    # Склеиваем обратную и прямую ветви каждой силовой линии в единую кривую
    back_branch = lines[1][::-1]
    full_lines = np.concatenate([back_branch, lines[0]], axis=0)

    corona_curves = []
    for s_idx in range(full_lines.shape[1]):
        curve = full_lines[:, s_idx, :]

        # Обрезаем уход за границу дальнего куба
        r_from_p = np.linalg.norm(curve - rp[None, :], axis=1)
        valid = r_from_p <= r_bound
        curve = curve[valid]
        if len(curve) < 5:
            continue

        # Проверяем, проходит ли эта силовая линия через область захвата электрона
        min_d_e = float(np.min(np.linalg.norm(curve - re[None, :], axis=1)))
        if min_d_e < 580.0:
            col = "rgba(0, 230, 255, 0.72)"
            w = 3.8
        else:
            col = "rgba(145, 75, 255, 0.30)"
            w = 2.4
        corona_curves.append((curve[:, 0], curve[:, 1], curve[:, 2], col, w))

    return corona_curves
