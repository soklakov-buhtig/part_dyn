import numpy as np
from constants import (
    DEFAULT_MEDIUM, CHI_BUCKLING_CRIT, DT_STEP, SUBSTEPS_PER_FRAME,
    HBAR_C_MEV_FM, M_E_MEV, R_E_COMPTON_FM,
)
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


def step_mpbi_wave(psi, dpsi, grid, medium=None, ext_coupling=0.0, n_substeps=5, psi_ext=None):
    """Волновая эволюция по функционалу E1+E2+E3+E4 с прямой сшивкой внешнего поля на гранях куба."""
    if medium is None:
        medium = DEFAULT_MEDIUM
    dx = grid["dx"]
    mask = grid["mask"]
    bnd_shell = 1.0 - mask

    cur_psi = psi.copy()
    cur_dpsi = dpsi.copy()
    chi_max = 0.0

    for _ in range(int(n_substeps)):
        energies, dE_dpsi = evaluate_energy_and_gradient(cur_psi, grid, medium, use_mask=True)
        chi_max = energies["chi_max"]

        accel = -dE_dpsi - float(ext_coupling) * cur_psi
        max_g = float(np.max(np.abs(accel)))
        dt = min(0.15 * dx, 0.03 / max(max_g, 1e-8))

        cur_dpsi = (cur_dpsi + dt * accel) * mask
        cur_psi = (cur_psi + dt * cur_dpsi) * mask
        if psi_ext is not None:
            cur_psi = cur_psi + bnd_shell * psi_ext

    return cur_psi, cur_dpsi, chi_max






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




#####
def step_coupled_trajectories(traj_state, psi_p, grid_p, psi_e, grid_e, scenario, medium=None, n_sub=SUBSTEPS_PER_FRAME):
    """
    Честный интегратор движения с явным постоянным шагом по времени DT_STEP из constants.py.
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

    dt = float(DT_STEP)
    eps_r = 2.5
    damp = 0.0  ##11 if "1s" in scenario else 0.0004

    step_rps = []
    step_res = []

    k_mag = float(medium["gamma_nl"]) * (HBAR_C_MEV_FM / M_E_MEV) * (R_E_COMPTON_FM ** 3)


    for _ in range(int(n_sub)):
        r_vec = re - rp
        grad_E = np.zeros(3, dtype=float)
        for axis in range(3):
            dr = np.zeros(3, dtype=float)
            dr[axis] = eps_r
            ep = _eval_mpbi_interaction_energy(r_vec + dr, mu_p, Q_p, mu_e, medium, scenario)
            em = _eval_mpbi_interaction_energy(r_vec - dr, mu_p, Q_p, mu_e, medium, scenario)
            grad_E[axis] = (ep - em) / (2.0 * eps_r)

#        f_total = -grad_E - damp * ve
        B_at_e = eval_total_far_field_B(
            re[None, :], rp, mu_p, Q_p, re + 1e6 * np.ones(3), mu_e
        )[0]
#        f_lorentz = 1.4e8 * np.cross(ve, B_at_e)
        f_lorentz = k_mag * np.cross(ve, B_at_e.ravel())


        f_total = -grad_E + f_lorentz - damp * ve


        ve = ve + dt * f_total
        vp = vp - dt * (f_total / mr)
        re = re + dt * ve
        rp = rp + dt * vp

        step_rps.append(rp.copy())
        step_res.append(re.copy())

    return {
        "rp": traj_state["rp"] + step_rps,
        "vp": vp,
        "re": traj_state["re"] + step_res,
        "ve": ve,
        "mass_ratio": mr,
    }

#####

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


def eval_partner_wave_tail(r_vecs, mu_partner, Q_partner, r_core_fm):
    """Вычисляет комплексный дальний волновой хвост партнёра в произвольных 3D-точках."""
    r = np.linalg.norm(r_vecs, axis=-1)
    r_safe = np.maximum(r, float(r_core_fm))
    r_hat = r_vecs / r_safe[..., None]

    # Проекция на магнитную ось партнёра и азимутальная фаза вихря
    mx, my, mz = map(float, mu_partner)
    ref = np.array([1.0, 0.0, 0.0]) if abs(mx) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(mu_partner, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(mu_partner, e1)

    c1 = np.sum(r_hat * e1, axis=-1)
    c2 = np.sum(r_hat * e2, axis=-1)
    cz = np.sum(r_hat * mu_partner, axis=-1)
    phi = np.arctan2(c2, c1)

    Qr = np.einsum("...i,ij->...j", r_hat, Q_partner)
    rQr = np.sum(r_hat * Qr, axis=-1)

    amp = (float(r_core_fm) / r_safe) * (1.0 + 0.35 * (cz ** 2) + 0.15 * rQr)
    return amp * np.exp(1j * phi)


def get_cube_orientation_matrix(dir_vec):
    """Строит ортонормированную матрицу поворота куба R вдоль вектора движения dir_vec."""
    if dir_vec is not None and float(np.linalg.norm(dir_vec)) > 1e-8:
        ez = np.asarray(dir_vec, dtype=float)
        ez /= np.linalg.norm(ez)
        ex_init = float(ez.item(0))
        ref = np.array([1.0, 0.0, 0.0]) if abs(ex_init) < 0.9 else np.array([0.0, 1.0, 0.0])
        ex = np.cross(ez, ref)
        ex /= np.linalg.norm(ex)
        ey = np.cross(ez, ex)
        return np.column_stack([ex, ey, ez])
    return np.eye(3)


def build_stitched_external_grid(grid, r_self, rot_mat, r_partner, mu_partner, Q_partner, r_core_partner):
    """Проецирует 3D-сетку кубика в лабораторную систему и вычисляет входящую волну партнёра."""
    local_pts = np.stack([grid["X"], grid["Y"], grid["Z"]], axis=-1)
    lab_pts = r_self + np.einsum("...j,ij->...i", local_pts, rot_mat)
    return eval_partner_wave_tail(lab_pts - r_partner, mu_partner, Q_partner, r_core_partner)


def integrate_stress_tensor_over_faces(psi_internal, grid, r_e, rot_mat, r_p, mu_p, Q_p, r_core_p, medium):
    """
    Сшивает внутреннее 3D-поле psi_internal с внешним полем протона на сетке куба Omega_e
    и вычисляет точную силу F = oint_{dOmega_e} T^(vac) * dS по 6 граням кубика.
    """
    alpha = float(medium["alpha_nl"])
    gamma = float(medium["gamma_nl"])
    dx = float(grid["dx"])
    dS = dx ** 2

    psi_ext = build_stitched_external_grid(grid, r_e, rot_mat, r_p, mu_p, Q_p, r_core_p)
    psi_tot = psi_internal + psi_ext

    gx = (np.roll(psi_tot, -1, 0) - np.roll(psi_tot, 1, 0)) / (2.0 * dx)
    gy = (np.roll(psi_tot, -1, 1) - np.roll(psi_tot, 1, 1)) / (2.0 * dx)
    gz = (np.roll(psi_tot, -1, 2) - np.roll(psi_tot, 1, 2)) / (2.0 * dx)

    u = np.abs(psi_tot) ** 2
    n_eff = 1.0 + (alpha * u) / (1.0 + gamma * u)
    grad_sq = np.abs(gx) ** 2 + np.abs(gy) ** 2 + np.abs(gz) ** 2
    pot_e1 = (alpha / gamma) * (u - np.log1p(gamma * u) / gamma) if gamma > 1e-12 else 0.5 * alpha * (u ** 2)
    lagrangian = 0.5 * grad_sq / (n_eff ** 2) - pot_e1

    grads = (gx, gy, gz)
    f_local = np.zeros(3, dtype=float)

    # Интегрируем поток тензора натяжений T_ij * n_j по 6 граням (i = 0, 1, 2; стороны - и +)
    for axis in range(3):
        sl_minus = [slice(None), slice(None), slice(None)]
        sl_plus = [slice(None), slice(None), slice(None)]
        sl_minus[axis] = 1
        sl_plus[axis] = -2
        t_minus = tuple(sl_minus)
        t_plus = tuple(sl_plus)

        gn_m = grads[axis][t_minus]
        gn_p = grads[axis][t_plus]
        lag_m = lagrangian[t_minus]
        lag_p = lagrangian[t_plus]

        for comp in range(3):
            gc_m = grads[comp][t_minus]
            gc_p = grads[comp][t_plus]
            T_plus = np.real(np.conj(gc_p) * gn_p) - (lag_p if comp == axis else 0.0)
            T_minus = np.real(np.conj(gc_m) * gn_m) - (lag_m if comp == axis else 0.0)
            f_local[comp] += float(np.sum(T_plus - T_minus)) * dS

    # Переводим силу из локального базиса повёрнутого куба в лабораторную систему
    return rot_mat @ f_local


def step_coupled_trajectories(traj_state, psi_p, grid_p, psi_e, grid_e, scenario, medium=None, n_sub=SUBSTEPS_PER_FRAME):
    """
    2-way FSI интегратор: сила на кубик Omega_e считается поверхностным интегралом
    тензора натяжений по 6 сшитым граням куба + магнитный отклик v x B_far.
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

    dt = float(DT_STEP)
    r_core_p = float(grid_p["L_half"])
    k_mag = float(medium["gamma_nl"]) * (HBAR_C_MEV_FM / M_E_MEV) * (R_E_COMPTON_FM ** 3)
    scale_face = (HBAR_C_MEV_FM / M_E_MEV) * float(grid_e["L_half"])

    step_rps = []
    step_res = []

    for sub_i in range(int(n_sub)):
        rot_e = get_cube_orientation_matrix(ve)

        # Каждые 25 подшагов пересчитываем полный поверхностный интеграл по 6 сшитым граням куба
        if sub_i % 25 == 0:
            f_faces = scale_face * integrate_stress_tensor_over_faces(
                psi_e, grid_e, re, rot_e, rp, mu_p, Q_p, r_core_p, medium
            )

        B_at_e = eval_total_far_field_B(
            re[None, :], rp, mu_p, Q_p, re + 1e6 * np.ones(3), mu_e
        )
        f_lorentz = k_mag * np.cross(ve, B_at_e.ravel())
        f_total = f_faces + f_lorentz

        ve = ve + dt * f_total
        vp = vp - dt * (f_total / mr)
        re = re + dt * ve
        rp = rp + dt * vp

        step_rps.append(rp.copy())
        step_res.append(re.copy())

    return {
        "rp": traj_state["rp"] + step_rps,
        "vp": vp,
        "re": traj_state["re"] + step_res,
        "ve": ve,
        "mass_ratio": mr,
    }
