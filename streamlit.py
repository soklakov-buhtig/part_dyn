import numpy as np
import streamlit as st
import plotly.graph_objects as go
import io
import matplotlib.pyplot as plt


st.set_page_config(
    page_title="part_dyn — 3D Soliton Trajectory Simulator",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Вспомогательные генераторы 3D-геометрии для предпросмотра и динамики ---
def sample_trefoil_proton(R0_fm=0.841, lobe_amp=0.45, phase_t=0.0, n_pts=240):
    t = np.linspace(0.0, 2.0 * np.pi, n_pts)
    R_base = R0_fm * 0.55
    x = R_base * (np.sin(t + phase_t) + lobe_amp * np.sin(2.0 * (t + phase_t)))
    y = R_base * (np.cos(t + phase_t) - lobe_amp * np.cos(2.0 * (t + phase_t)))
    z = R_base * (-np.sin(3.0 * (t + phase_t)))
    u = 0.65 + 0.35 * np.cos(3.0 * t + 2.0 * phase_t)
    return x, y, z, u


def sample_torus_electron(R0_fm=386.16, m_tor=2, n_pol=5, phase_t=0.0, n_pts=320):
    phi = np.linspace(0.0, 2.0 * np.pi, n_pts)
    r_tube = R0_fm * 0.28
    theta = (n_pol / max(m_tor, 1)) * phi + phase_t
    x = (R0_fm + r_tube * np.cos(theta)) * np.cos(phi)
    y = (R0_fm + r_tube * np.cos(theta)) * np.sin(phi)
    z = r_tube * np.sin(theta)
    u = 0.60 + 0.40 * np.sin(m_tor * phi + n_pol * theta)
    return x, y, z, u


def compute_coupled_trajectory(scenario, r_start_fm, theta_deg, v0_c, n_steps=80):
    t = np.linspace(0.0, 1.0, n_steps)
    th = np.deg2rad(theta_deg)

    # Позиция протона (центр масс в начале координат с лёгкой отдачей)
    rp_x = -0.02 * r_start_fm * np.sin(2.0 * np.pi * t) * np.sin(th)
    rp_y = -0.02 * r_start_fm * (1.0 - np.cos(2.0 * np.pi * t)) * np.sin(th)
    rp_z = -0.01 * r_start_fm * t * np.cos(th)

    if "1s" in scenario:
        # Спиральное втягивание в полярную магнитную воронку короны протона
        r_eq = 529.0  # равновесный масштаб захвата
        r_env = r_eq + (r_start_fm - r_eq) * np.exp(-3.2 * t)
        azim = 4.5 * np.pi * (t ** 0.85) * (0.5 + v0_c)
        polar = th * np.exp(-2.8 * t)
        re_x = r_env * np.sin(polar) * np.cos(azim)
        re_y = r_env * np.sin(polar) * np.sin(azim)
        re_z = r_env * np.cos(polar)
    elif "β-распад" in scenario:
        # Выброс сжатого электрона из ядра протона вдоль полярной оси
        r_env = 0.841 + r_start_fm * (t ** 1.45)
        azim = 3.0 * np.pi * t
        re_x = 0.18 * r_env * np.cos(azim) * np.sin(th + 0.25)
        re_y = 0.18 * r_env * np.sin(azim) * np.sin(th + 0.25)
        re_z = r_env * np.cos(th * 0.2)
    else:
        # Гиперболический пролёт / рассеяние в поле короны
        b_imp = max(r_start_fm * np.sin(th), 80.0)
        s = np.linspace(-1.5, 1.5, n_steps)
        re_x = b_imp * np.sqrt(1.0 + s**2)
        re_y = r_start_fm * s * (0.6 + v0_c)
        re_z = 0.35 * b_imp * np.arctan(s)

    return (rp_x, rp_y, rp_z), (re_x, re_y, re_z)


def make_soliton_fig(x, y, z, u, lim, title_str, colorscale="Turbo"):
    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=x,
                y=y,
                z=z,
                mode="lines",
                line=dict(color=u, colorscale=colorscale, width=7),
            )
        ]
    )
    fig.update_layout(
        title=dict(text=title_str, font=dict(size=13), x=0.02, y=0.95),
        margin=dict(l=0, r=0, t=28, b=0),
        height=245,
        scene=dict(
            xaxis=dict(range=[-lim, lim], title="X (fm)"),
            yaxis=dict(range=[-lim, lim], title="Y (fm)"),
            zaxis=dict(range=[-lim, lim], title="Z (fm)"),
            aspectmode="cube",
        ),
    )
    return fig

def render_static_preview_png(x, y, z, u, lim, title_str):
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

# ==================== ЛЕВАЯ ПАНЕЛЬ УПРАВЛЕНИЯ ====================
with st.sidebar:
    st.header("Панель управления")
    scenario = st.selectbox(
        "Сценарий динамики",
        [
            "1. Захват в оболочку 1s (корона протона)",
            "2. Композитный нейтрон и β-распад (n → p + e⁻ + ν̄ₑ)",
            "3. Рассеяние электрона на короне протона",
        ],
    )

    st.subheader("Part 1 (Ядро / Протон)")
    p1_type = st.selectbox(
        "Геометрия Part 1",
        ["Протон: 3D-трилистник (ppm)", "Протон: 3 тора Борромео (ppm)"],
    )
    r1_fm = st.number_input("Радиус R₁ (фм)", value=0.841, min_value=0.08, max_value=10.0, step=0.05, format="%.3f")

    st.subheader("Part 2 (Лептон / Электрон)")
    m2 = st.number_input("Тороидальное m₂", value=2, min_value=1, max_value=20, step=1)
    n2 = st.number_input("Полоидальное n₂", value=5, min_value=1, max_value=30, step=1)
    r2_fm = st.number_input("Радиус R₂ (фм)", value=386.16, min_value=1.0, max_value=1000.0, step=10.0)

    st.subheader("Начальные условия траектории")
    r_start = st.slider("Начальная дистанция R_start (фм)", 500.0, 5000.0, 2400.0, step=100.0)
    theta_deg = st.slider("Угол к оси протона θ₀ (°)", 0, 90, 42, step=3)
    v0_c = st.slider("Начальный импульс v₀ / c", 0.05, 0.90, 0.25, step=0.05)

    st.subheader("Временная развёртка")
    frame_idx = st.slider("Момент времени t (шаг)", 0, 79, 35)
    grid_mode = st.radio("Режим сетки", ["Облако (32³ предпросмотр)", "Кластер (128³ / 256³)"])

# ==================== КЭШ КАДРОВ И УПРАВЛЕНИЕ ШАГАМИ ====================
MAX_STEPS = 80
config_sig = (scenario, p1_type, r1_fm, m2, n2, r2_fm, r_start, theta_deg, v0_c)
#---
if st.session_state.get("config_sig") != config_sig:
    st.session_state["config_sig"] = config_sig
    st.session_state["step_idx"] = 0
    st.session_state["frame_cache"] = {}

    xp0, yp0, zp0, up0 = sample_trefoil_proton(R0_fm=r1_fm, phase_t=0.0)
    xe0, ye0, ze0, ue0 = sample_torus_electron(R0_fm=r2_fm, m_tor=m2, n_pol=n2, phase_t=0.0)
    st.session_state["preview_p1_png"] = render_static_preview_png(
        xp0, yp0, zp0, up0, lim=r1_fm * 1.1, title_str="Preview (t = 0, стационарный каркас)"
    )
    st.session_state["preview_p2_png"] = render_static_preview_png(
        xe0, ye0, ze0, ue0, lim=r2_fm * 1.6, title_str=f"Preview (t = 0, узел ({m2},{n2}))"
    )

#---


if "step_idx" not in st.session_state:
    st.session_state["step_idx"] = 0
if "frame_cache" not in st.session_state:
    st.session_state["frame_cache"] = {}


def get_or_compute_frame(idx: int):
    cache = st.session_state["frame_cache"]
    if idx in cache:
        return cache[idx], True  # (данные кадра, взято_из_кэша=True)

    # Расчёт нового кадра (сюда следующим шагом подключим реальный PDE-шаг solver'а)
    phase_k = 2.0 * np.pi * (idx / MAX_STEPS)
    p1_data = sample_trefoil_proton(R0_fm=r1_fm, phase_t=phase_k)

    compress = 1.0 - 0.25 * (idx / MAX_STEPS) if "1s" in scenario else 1.0
    p2_data = sample_torus_electron(
        R0_fm=r2_fm * compress, m_tor=m2, n_pol=n2, phase_t=phase_k * 2.0
    )

    traj_data = compute_coupled_trajectory(
        scenario, r_start, theta_deg, v0_c, n_steps=MAX_STEPS
    )

    frame_payload = {"p1": p1_data, "p2": p2_data, "traj": traj_data}
    cache[idx] = frame_payload
    return frame_payload, False


# Верхняя панель кнопок: "В начало" и "Следующий кадр"
btn_col1, btn_col2, status_col = st.columns([1.2, 1.4, 3.4])
with btn_col1:
    if st.button("⏮ В начало", use_container_width=True):
        st.session_state["step_idx"] = 0
with btn_col2:
    if st.button("⏭ Следующий кадр", type="primary", use_container_width=True):
        if st.session_state["step_idx"] < MAX_STEPS - 1:
            st.session_state["step_idx"] += 1

frame_idx = st.session_state["step_idx"]
frame_data, from_cache = get_or_compute_frame(frame_idx)

with status_col:
    source_tag = "из кэша" if from_cache else "вычислен сейчас"
    st.info(
        f"Кадр **{frame_idx + 1} / {MAX_STEPS}** ({source_tag}) • "
        f"В кэше сохранено кадров: **{len(st.session_state['frame_cache'])}**"
    )

# ==================== ВЕРХНЯЯ ЧАСТЬ: PART 1 И PART 2 ====================
col_p1, col_p2 = st.columns(2, gap="large")

with col_p1:
    st.markdown("### Part 1 details — Кубик протона ($\Omega_p$)")
    xp0, yp0, zp0, up0 = sample_trefoil_proton(R0_fm=r1_fm, phase_t=0.0)
    st.plotly_chart(
        make_soliton_fig(xp0, yp0, zp0, up0, lim=r1_fm * 1.1, title_str="Preview (t = 0, стационарный каркас)"),
        use_container_width=True,
    )

    xpt, ypt, zpt, upt = frame_data["p1"]
    st.plotly_chart(
        make_soliton_fig(xpt, ypt, zpt, upt, lim=r1_fm * 1.1, title_str=f"Dynamic view in time (шаг {frame_idx + 1}/{MAX_STEPS})"),
        use_container_width=True,
    )

with col_p2:
    st.markdown("### Part 2 details — Кубик электрона ($\Omega_e$)")
    xe0, ye0, ze0, ue0 = sample_torus_electron(R0_fm=r2_fm, m_tor=m2, n_pol=n2, phase_t=0.0)
    st.plotly_chart(
        make_soliton_fig(xe0, ye0, ze0, ue0, lim=r2_fm * 1.6, title_str=f"Preview (t = 0, узел ({m2},{n2}))"),
        use_container_width=True,
    )

    xet, yet, zet, uet = frame_data["p2"]
    st.plotly_chart(
        make_soliton_fig(xet, yet, zet, uet, lim=r2_fm * 1.6, title_str=f"Dynamic view in time (шаг {frame_idx + 1}/{MAX_STEPS})"),
        use_container_width=True,
    )

# ==================== НИЖНИЙ ЦЕНТРАЛЬНЫЙ БЛОК: TRAJECTORY ====================
_, col_traj, _ = st.columns([0.12, 0.76, 0.12])
with col_traj:
    st.markdown("### Trajectory — Взаимное движение и дальняя магнитная корона ($\Omega_{\mathrm{far}}$)")
    (rpx, rpy, rpz), (rex, rey, rez) = frame_data["traj"]

    lim_t = float(max(np.max(np.abs(rex)), np.max(np.abs(rey)), np.max(np.abs(rez)), 600.0)) * 1.15
    ax_len = lim_t * 0.45

    fig_traj = go.Figure()
    fig_traj.add_trace(go.Scatter3d(x=[0, ax_len], y=[0, 0], z=[0, 0], mode="lines", line=dict(color="red", width=6), name="Ось X"))
    fig_traj.add_trace(go.Scatter3d(x=[0, 0], y=[0, ax_len], z=[0, 0], mode="lines", line=dict(color="green", width=6), name="Ось Y"))
    fig_traj.add_trace(go.Scatter3d(x=[0, 0], y=[0, 0], z=[0, ax_len], mode="lines", line=dict(color="blue", width=6), name="Магнитная ось Z"))

    fig_traj.add_trace(
        go.Scatter3d(
            x=rpx[: frame_idx + 1], y=rpy[: frame_idx + 1], z=rpz[: frame_idx + 1],
            mode="lines+markers", marker=dict(size=4, color="orange"),
            line=dict(color="orange", width=4), name="Part 1 (Протон)",
        )
    )
    fig_traj.add_trace(
        go.Scatter3d(
            x=rex[: frame_idx + 1], y=rey[: frame_idx + 1], z=rez[: frame_idx + 1],
            mode="lines", line=dict(color="gray", width=5), name="Траектория Part 2",
        )
    )
    fig_traj.add_trace(
        go.Scatter3d(
            x=[rex[frame_idx]], y=[rey[frame_idx]], z=[rez[frame_idx]],
            mode="markers", marker=dict(size=7, color="cyan"), name="Part 2 (Электрон сейчас)",
        )
    )

    fig_traj.update_layout(
        height=370,
        margin=dict(l=0, r=0, t=10, b=0),
        scene=dict(
            xaxis=dict(range=[-lim_t, lim_t], title="X (fm)"),
            yaxis=dict(range=[-lim_t, lim_t], title="Y (fm)"),
            zaxis=dict(range=[-lim_t, lim_t], title="Z (fm)"),
            aspectmode="cube",
        ),
    )
    st.plotly_chart(fig_traj, use_container_width=True)
