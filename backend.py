
import io
import numpy as np
import matplotlib.pyplot as plt


def sample_trefoil_proton(R0_fm=0.841, lobe_amp=0.45, phase_t=0.0, n_pts=240):
    """Генерирует 3D-координаты и плотность единой трёхлепестковой петли протона."""
    t = np.linspace(0.0, 2.0 * np.pi, n_pts)
    R_base = R0_fm * 0.55
    x = R_base * (np.sin(t + phase_t) + lobe_amp * np.sin(2.0 * (t + phase_t)))
    y = R_base * (np.cos(t + phase_t) - lobe_amp * np.cos(2.0 * (t + phase_t)))
    z = R_base * (-np.sin(3.0 * (t + phase_t)))
    u = 0.65 + 0.35 * np.cos(3.0 * t + 2.0 * phase_t)
    return x, y, z, u


def sample_torus_electron(R0_fm=386.16, m_tor=2, n_pol=5, phase_t=0.0, n_pts=320):
    """Генерирует 3D-координаты и плотность тороидально-полоидального вихря лептона (m, n)."""
    phi = np.linspace(0.0, 2.0 * np.pi, n_pts)
    r_tube = R0_fm * 0.28
    theta = (n_pol / max(m_tor, 1)) * phi + phase_t
    x = (R0_fm + r_tube * np.cos(theta)) * np.cos(phi)
    y = (R0_fm + r_tube * np.cos(theta)) * np.sin(phi)
    z = r_tube * np.sin(theta)
    u = 0.60 + 0.40 * np.sin(m_tor * phi + n_pol * theta)
    return x, y, z, u


def compute_coupled_trajectory(scenario, r_start_fm, theta_deg, v0_c, n_steps=80):
    """Вычисляет траектории центров масс Part 1 (протон) и Part 2 (электрон)."""
    t = np.linspace(0.0, 1.0, n_steps)
    th = np.deg2rad(theta_deg)

    rp_x = -0.02 * r_start_fm * np.sin(2.0 * np.pi * t) * np.sin(th)
    rp_y = -0.02 * r_start_fm * (1.0 - np.cos(2.0 * np.pi * t)) * np.sin(th)
    rp_z = -0.01 * r_start_fm * t * np.cos(th)

    if "1s" in scenario:
        r_eq = 529.0
        r_env = r_eq + (r_start_fm - r_eq) * np.exp(-3.2 * t)
        azim = 4.5 * np.pi * (t ** 0.85) * (0.5 + v0_c)
        polar = th * np.exp(-2.8 * t)
        re_x = r_env * np.sin(polar) * np.cos(azim)
        re_y = r_env * np.sin(polar) * np.sin(azim)
        re_z = r_env * np.cos(polar)
    elif "β-распад" in scenario:
        r_env = 0.841 + r_start_fm * (t ** 1.45)
        azim = 3.0 * np.pi * t
        re_x = 0.18 * r_env * np.cos(azim) * np.sin(th + 0.25)
        re_y = 0.18 * r_env * np.sin(azim) * np.sin(th + 0.25)
        re_z = r_env * np.cos(th * 0.2)
    else:
        b_imp = max(r_start_fm * np.sin(th), 80.0)
        s = np.linspace(-1.5, 1.5, n_steps)
        re_x = b_imp * np.sqrt(1.0 + s ** 2)
        re_y = r_start_fm * s * (0.6 + v0_c)
        re_z = 0.35 * b_imp * np.arctan(s)

    return (rp_x, rp_y, rp_z), (re_x, re_y, re_z)


def render_static_preview_png(x, y, z, u, lim, title_str):
    """Рендерит статичную PNG-картинку начального состояния (t = 0) без нагрузки на WebGL."""
    fig = plt.figure(figsize=(4.2, 3.0), dpi=120, facecolor="#0e1117")
    ax = fig.add_subplot(111, projection="3d", facecolor="#0e1117")
    ax.scatter(x, y, z, c=u, cmap="turbo", s=16, alpha=0.95)
    ax.plot(x, y, z, color="white", alpha=0.25, linewidth=0.8)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_title(title_str, color="white", fontsize=10, pad=6)
    ax.tick_params(colors="gray", labelsize=7)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", facecolor="#0e1117")
    plt.close(fig)
    return buf.getvalue()


def build_initial_previews(r1_fm, r2_fm, m2, n2):
    """Создаёт пару статичных PNG-превью для Part 1 и Part 2 при смене конфигурации."""
    xp0, yp0, zp0, up0 = sample_trefoil_proton(R0_fm=r1_fm, phase_t=0.0)
    xe0, ye0, ze0, ue0 = sample_torus_electron(R0_fm=r2_fm, m_tor=m2, n_pol=n2, phase_t=0.0)

    png_p1 = render_static_preview_png(
        xp0, yp0, zp0, up0, lim=r1_fm * 1.1, title_str="Preview (t = 0, стационарный каркас)"
    )
    png_p2 = render_static_preview_png(
        xe0, ye0, ze0, ue0, lim=r2_fm * 1.6, title_str=f"Preview (t = 0, узел ({m2},{n2}))"
    )
    return png_p1, png_p2


def compute_simulation_step(idx, max_steps, params):
    """
    Главная точка входа расчёта одного шага эволюции (idx).
    Сюда следующим этапом подключаются реальные 3D-решатели доменов Omega_p, Omega_e и Omega_far.
    """
    scenario = params["scenario"]
    r1_fm = params["r1_fm"]
    m2 = params["m2"]
    n2 = params["n2"]
    r2_fm = params["r2_fm"]
    r_start = params["r_start"]
    theta_deg = params["theta_deg"]
    v0_c = params["v0_c"]

    phase_k = 2.0 * np.pi * (idx / max_steps)
    p1_data = sample_trefoil_proton(R0_fm=r1_fm, phase_t=phase_k)

    compress = 1.0 - 0.25 * (idx / max_steps) if "1s" in scenario else 1.0
    p2_data = sample_torus_electron(
        R0_fm=r2_fm * compress, m_tor=m2, n_pol=n2, phase_t=phase_k * 2.0
    )

    traj_data = compute_coupled_trajectory(
        scenario, r_start, theta_deg, v0_c, n_steps=max_steps
    )

    return {"p1": p1_data, "p2": p2_data, "traj": traj_data}
