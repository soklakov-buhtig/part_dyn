import numpy as np
import streamlit as st
import plotly.graph_objects as go
from backend import build_initial_previews, compute_simulation_step
from postprocessor import generate_corona_field_lines, make_wireframe_cube_edges



st.set_page_config(
    page_title="part_dyn — 3D Soliton Trajectory Simulator",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    [data-testid="stMetricLabel"] p { font-size: 0.080rem !important; }
    [data-testid="stMetricValue"] { font-size: 1.25rem !important; line-height: 1.15 !important; }
    [data-testid="stMetric"] { padding: 0.1rem 0 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


def make_soliton_fig(x, y, z, u, lim, title_str, colorscale="Turbo"):
    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=x, y=y, z=z,
                mode="markers",
                marker=dict(size=5, color=u, colorscale=colorscale, opacity=0.9),
            )
        ]
    )

    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title_str, font=dict(size=13), x=0.02, y=0.95),
        margin=dict(l=10, r=10, t=28, b=15),
#        margin=dict(l=0, r=0, t=28, b=0),
        uirevision="soliton_cam",
        height=360,

        scene=dict(
            uirevision=str(config_sig),
            xaxis=dict(range=[-lim, lim], title="X (fm)"),
            yaxis=dict(range=[-lim, lim], title="Y (fm)"),
            zaxis=dict(range=[-lim, lim], title="Z (fm)"),
            aspectmode="cube",
        ),
    )
    return fig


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
        ["Протон: 3 тора Борромео (ppm)", "Протон: 3D-трилистник (ppm)"],
    )
    r1_fm = st.number_input("Радиус R₁ (фм)", value=0.841, min_value=0.08, max_value=10.0, step=0.05, format="%.3f")

    st.subheader("Part 2 (Лептон / Электрон)")
    m2 = st.number_input("Тороидальное m₂", value=2, min_value=1, max_value=20, step=1)
    n2 = st.number_input("Полоидальное n₂", value=5, min_value=1, max_value=30, step=1)
    r2_fm = st.number_input("Радиус R₂ (фм)", value=386.16, min_value=1.0, max_value=1000.0, step=10.0)

    st.subheader("Начальные условия траектории")
#    r_start = st.slider("Начальная дистанция R_start (фм)", 500.0, 5000.0, 2400.0, step=100.0)
#    r_start = st.slider("Начальная дистанция R_start (фм)", 1000.0, 150000.0, 52900.0, step=1000.0)
    r_start = st.slider("Начальная дистанция R_start (фм)", 500.0, 100000.0, 8500.0, step=100.0)
    theta_deg = st.slider("Угол к оси протона θ₀ (°)", 0, 90, 42, step=3)
    v0_c = st.slider("Начальный импульс v₀ / c", 0.00001, 0.900, 0.250, step=0.001, format="%.3f")

    st.subheader("Режим вычислений")
    grid_mode = st.radio("Режим сетки", ["Облако (32³ предпросмотр)", "Кластер (128³ / 256³)"])

# ==================== КЭШ КАДРОВ И УПРАВЛЕНИЕ ШАГАМИ ====================
# ==================== КЭШ КАДРОВ И УПРАВЛЕНИЕ ШАГАМИ ====================
MAX_STEPS = 80
params = {
    "scenario": scenario,
    "p1_type": p1_type,
    "r1_fm": r1_fm,
    "m2": m2,
    "n2": n2,
    "r2_fm": r2_fm,
    "r_start": r_start,
    "theta_deg": theta_deg,
    "v0_c": v0_c,
    "grid_mode": grid_mode,
}
config_sig = tuple(params.values())

if st.session_state.get("config_sig") != config_sig:
    st.session_state["config_sig"] = config_sig
    st.session_state["step_idx"] = 0
    st.session_state["frame_cache"] = {}
#    png1, png2 = build_initial_previews(r1_fm, r2_fm, m2, n2)
    png1, png2 = build_initial_previews(r1_fm, r2_fm, m2, n2, p1_type=p1_type)

    st.session_state["preview_p1_png"] = png1
    st.session_state["preview_p2_png"] = png2

if "step_idx" not in st.session_state:
    st.session_state["step_idx"] = 0
if "frame_cache" not in st.session_state:
    st.session_state["frame_cache"] = {}

# ==================== СТАТИЧНЫЕ ПРЕВЬЮ (t = 0) ====================
prev_col1, prev_col2 = st.columns(2, gap="large")
with prev_col1:
    st.markdown("### Part 1 details — Кубик протона ($\Omega_p$)")
    st.image(st.session_state["preview_p1_png"], use_container_width=True)
with prev_col2:
    st.markdown("### Part 2 details — Кубик электрона ($\Omega_e$)")
    st.image(st.session_state["preview_p2_png"], use_container_width=True)
# ==================== ВЫЧИСЛЕНИЕ ТЕКУЩЕГО КАДРА ====================
frame_idx = st.session_state["step_idx"]
cache = st.session_state["frame_cache"]
if frame_idx in cache:
    frame_data = cache[frame_idx]
    from_cache = True
else:
    prev_f = cache.get(frame_idx - 1) if frame_idx > 0 else None
    frame_data = compute_simulation_step(frame_idx, MAX_STEPS, params, prev_frame=prev_f)
    cache[frame_idx] = frame_data
    from_cache = False



# ==================== ЖИВЫЕ 3D-ОКНА ЭВОЛЮЦИИ ====================
col_p1, col_mid, col_p2 = st.columns([1.0, 0.34, 1.0], gap="medium")
with col_p1:
    xpt, ypt, zpt, upt = frame_data["p1"]
    st.plotly_chart(
        make_soliton_fig(xpt, ypt, zpt, upt, lim=r1_fm * 1.1, title_str=f"Dynamic view in time (шаг {frame_idx + 1}/{MAX_STEPS})"),
        use_container_width=True,
        key="p1_dyn_chart",
    )

with col_mid:
    (rpx, rpy, rpz), (rex, rey, rez) = frame_data["traj"]
    ex, ey, ez = float(rex[-1]), float(rey[-1]), float(rez[-1])
    dist_r = float(np.sqrt((ex - rpx[-1])**2 + (ey - rpy[-1])**2 + (ez - rpz[-1])**2))  
#    (rpx, rpy, rpz), (rex, rey, rez) = frame_data["traj"]
#    ex, ey, ez = float(rex[frame_idx]), float(rey[frame_idx]), float(rez[frame_idx])
#    dist_r = float(np.sqrt((ex - rpx[frame_idx])**2 + (ey - rpy[frame_idx])**2 + (ez - rpz[frame_idx])**2))
    st.markdown("#### Координаты Part 2")
    st.metric("X₂ (фм)", f"{ex:,.1f}")
    st.metric("Y₂ (фм)", f"{ey:,.1f}")
    st.metric("Z₂ (фм)", f"{ez:,.1f}")
    st.metric("Дистанция R (фм)", f"{dist_r:,.1f}")
    f_react = frame_data["traj_state"].get("f_react", np.zeros(3))
    m_react = frame_data["traj_state"].get("m_react", np.zeros(3))
    st.metric("|F_react| протона", f"{float(np.linalg.norm(f_react)):.3e}")
    st.metric("|M_react| протона", f"{float(np.linalg.norm(m_react)):.3e}")

with col_p2:
    xet, yet, zet, uet = frame_data["p2"]
    st.plotly_chart(
        make_soliton_fig(xet, yet, zet, uet, lim=r2_fm * 1.6, title_str=f"Dynamic view in time (шаг {frame_idx + 1}/{MAX_STEPS})"),
        use_container_width=True,
        key="p2_dyn_chart",
    )

# ==================== ЖИВЫЕ 3D-ОКНА ЭВОЛЮЦИИ ====================
# ==================== ПАНЕЛЬ УПРАВЛЕНИЯ КАДРАМИ (РЯДОМ С ТРАЕКТОРИЕЙ) ====================
def _go_start():
    st.session_state["step_idx"] = 0

def _go_next():
    if st.session_state["step_idx"] < MAX_STEPS - 1:
        st.session_state["step_idx"] += 1

btn_col1, btn_col2, status_col = st.columns([1.2, 1.4, 3.4])
with btn_col1:
    st.button("⏮ В начало", use_container_width=True, on_click=_go_start)
with btn_col2:
    st.button("⏭ Следующий кадр", type="primary", use_container_width=True, on_click=_go_next)
with status_col:
    source_tag = "из кэша" if from_cache else "вычислен сейчас"
    st.info(
        f"Кадр **{frame_idx + 1} / {MAX_STEPS}** ({source_tag}) • "
        f"В кэше сохранено кадров: **{len(cache)}**"
    )

# ==================== ЖИВЫЕ 3D-ОКНА ЭВОЛЮЦИИ ====================
# ==================== НИЖНИЙ ЦЕНТРАЛЬНЫЙ БЛОК: TRAJECTORY ====================
_, col_traj, _ = st.columns([0.12, 0.76, 0.12])
with col_traj:
    st.markdown("### Trajectory — Взаимное движение и дальняя магнитная корона ($\Omega_{\mathrm{far}}$)")
    (rpx, rpy, rpz), (rex, rey, rez) = frame_data["traj"]

#    lim_t = float(max(np.max(np.abs(rex)), np.max(np.abs(rey)), np.max(np.abs(rez)), 950.0)) * 1.18

    dist_now = float(np.sqrt(
        (rex[frame_idx] - rpx[frame_idx]) ** 2
        + (rey[frame_idx] - rpy[frame_idx]) ** 2
        + (rez[frame_idx] - rpz[frame_idx]) ** 2
    ))
#    lim_t = max(dist_now * 4.0, 10.0)
    lim_t = max(float(r_start) * 4.0, float(r2_fm) * 4.0)


    ax_len = lim_t * 0.45

    fig_traj = go.Figure()
    fig_traj.add_trace(go.Scatter3d(x=[0, ax_len], y=[0, 0], z=[0, 0], mode="lines", line=dict(color="red", width=6), name="Ось X"))
    fig_traj.add_trace(go.Scatter3d(x=[0, 0], y=[0, ax_len], z=[0, 0], mode="lines", line=dict(color="green", width=6), name="Ось Y"))
    fig_traj.add_trace(go.Scatter3d(x=[0, 0], y=[0, 0], z=[0, ax_len], mode="lines", line=dict(color="blue", width=6), name="Магнитная ось Z"))

    # Отрисовка трёхуровневой замкнутой магнитной короны протона
#    p_cur = np.array([rpx[frame_idx], rpy[frame_idx], rpz[frame_idx]])
#    corona_loops = generate_corona_field_lines(p_cur, r_max_fm=lim_t * 0.85, n_loops=16)
    p_cur = np.array([rpx[frame_idx], rpy[frame_idx], rpz[frame_idx]])
    e_cur = np.array([rex[frame_idx], rey[frame_idx], rez[frame_idx]])
#    corona_loops = generate_corona_field_lines(p_cur, pos_e=e_cur, r_max_fm=lim_t * 0.85, n_loops=16)

    for l_idx, (lx, ly, lz, l_col, l_w) in enumerate(frame_data["corona"]):
        fig_traj.add_trace(
            go.Scatter3d(
                x=lx, y=ly, z=lz,
                mode="lines",
                line=dict(color=l_col, width=l_w),
                name="Магнитная корона (B₁ + B₂)" if l_idx == 0 else None,
                showlegend=(l_idx == 0),
            )
        )


##
    fig_traj.add_trace(
        go.Scatter3d(
            x=rpx, y=rpy, z=rpz,
            mode="lines",
            line=dict(color="orange", width=4), name="Part 1 (Протон)",
        )
    )
    fig_traj.add_trace(
        go.Scatter3d(
            x=rex, y=rey, z=rez,
            mode="lines", line=dict(color="gray", width=5), name="Траектория Part 2",
        )
    )

    p_cur = np.array([rpx[-1], rpy[-1], rpz[-1]])
    e_cur = np.array([rex[-1], rey[-1], rez[-1]])
    e_dir = (e_cur - np.array([rex[-2], rey[-2], rez[-2]])) if len(rex) > 1 else None

    bx1, by1, bz1 = make_wireframe_cube_edges(p_cur, half_size=float(r1_fm) * 1.3)
    fig_traj.add_trace(
        go.Scatter3d(
            x=bx1, y=by1, z=bz1,
            mode="lines",
            line=dict(color="orange", width=3),
            name=f"Кубик Ω_p (±{r1_fm * 1.3:.2f} фм)",
        )
    )

    bx2, by2, bz2 = make_wireframe_cube_edges(e_cur, half_size=float(r2_fm) * 1.6, dir_vec=e_dir)
    fig_traj.add_trace(
        go.Scatter3d(
            x=bx2, y=by2, z=bz2,
            mode="lines",
            line=dict(color="cyan", width=3),
            name=f"Кубик Ω_e (±{r2_fm * 1.6:.1f} фм)",
        )
    )

    fig_traj.add_trace(
        go.Scatter3d(
            x=[rex[-1]], y=[rey[-1]], z=[rez[-1]],
            mode="markers", marker=dict(size=7, color="cyan"), name="Part 2 (Электрон сейчас)",
        )
    )

    fig_traj.update_layout(
        template="plotly_dark",
        height=370,
        margin=dict(l=0, r=0, t=10, b=0),
        uirevision=str(config_sig),
        scene=dict(
            uirevision=str(config_sig),
            xaxis=dict(range=[-lim_t, lim_t], title="X (fm)"),
            yaxis=dict(range=[-lim_t, lim_t], title="Y (fm)"),
            zaxis=dict(range=[-lim_t, lim_t], title="Z (fm)"),
            aspectmode="cube",
        ),
    )
    st.plotly_chart(fig_traj, use_container_width=True, key="traj_3d_chart")
