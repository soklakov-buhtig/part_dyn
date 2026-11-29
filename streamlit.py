import numpy as np
import streamlit as st
import plotly.graph_objects as go
from backend import build_initial_previews, compute_simulation_step

st.set_page_config(
    page_title="part_dyn — 3D Soliton Trajectory Simulator",
    layout="wide",
    initial_sidebar_state="expanded",
)


def make_soliton_fig(x, y, z, u, lim, title_str, colorscale="Turbo"):
    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=x, y=y, z=z,
                mode="lines",
                line=dict(color=u, colorscale=colorscale, width=7),
            )
        ]
    )
    fig.update_layout(
        template="plotly_dark",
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

    st.subheader("Режим вычислений")
    grid_mode = st.radio("Режим сетки", ["Облако (32³ предпросмотр)", "Кластер (128³ / 256³)"])

# ==================== КЭШ КАДРОВ И УПРАВЛЕНИЕ ШАГАМИ ====================
# ==================== СТАТИЧНЫЕ ПРЕВЬЮ (t = 0) ====================
prev_col1, prev_col2 = st.columns(2, gap="large")
with prev_col1:
    st.markdown("### Part 1 details — Кубик протона ($\Omega_p$)")
    st.image(st.session_state["preview_p1_png"], use_container_width=True)
with prev_col2:
    st.markdown("### Part 2 details — Кубик электрона ($\Omega_e$)")
    st.image(st.session_state["preview_p2_png"], use_container_width=True)
# ==================== ПАНЕЛЬ УПРАВЛЕНИЯ КАДРАМИ ====================
btn_col1, btn_col2, status_col = st.columns([1.2, 1.4, 3.4])
with btn_col1:
    if st.button("⏮ В начало", use_container_width=True):
        st.session_state["step_idx"] = 0
with btn_col2:
    if st.button("⏭ Следующий кадр", type="primary", use_container_width=True):
        if st.session_state["step_idx"] < MAX_STEPS - 1:
            st.session_state["step_idx"] += 1

frame_idx = st.session_state["step_idx"]
cache = st.session_state["frame_cache"]
if frame_idx in cache:
    frame_data = cache[frame_idx]
    from_cache = True
else:
    frame_data = compute_simulation_step(frame_idx, MAX_STEPS, params)
    cache[frame_idx] = frame_data
    from_cache = False

with status_col:
    source_tag = "из кэша" if from_cache else "вычислен сейчас"
    st.info(
        f"Кадр **{frame_idx + 1} / {MAX_STEPS}** ({source_tag}) • "
        f"В кэше сохранено кадров: **{len(cache)}**"
    )
# ==================== ЖИВЫЕ 3D-ОКНА ЭВОЛЮЦИИ ====================
col_p1, col_p2 = st.columns(2, gap="large")
with col_p1:
    xpt, ypt, zpt, upt = frame_data["p1"]
    st.plotly_chart(
        make_soliton_fig(xpt, ypt, zpt, upt, lim=r1_fm * 1.1, title_str=f"Dynamic view in time (шаг {frame_idx + 1}/{MAX_STEPS})"),
        use_container_width=True,
        key="p1_dyn_chart",
    )
with col_p2:
    xet, yet, zet, uet = frame_data["p2"]
    st.plotly_chart(
        make_soliton_fig(xet, yet, zet, uet, lim=r2_fm * 1.6, title_str=f"Dynamic view in time (шаг {frame_idx + 1}/{MAX_STEPS})"),
        use_container_width=True,
        key="p2_dyn_chart",
    )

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
    png1, png2 = build_initial_previews(r1_fm, r2_fm, m2, n2)
    st.session_state["preview_p1_png"] = png1
    st.session_state["preview_p2_png"] = png2

if "step_idx" not in st.session_state:
    st.session_state["step_idx"] = 0
if "frame_cache" not in st.session_state:
    st.session_state["frame_cache"] = {}

btn_col1, btn_col2, status_col = st.columns([1.2, 1.4, 3.4])
with btn_col1:
    if st.button("⏮ В начало", use_container_width=True):
        st.session_state["step_idx"] = 0
with btn_col2:
    if st.button("⏭ Следующий кадр", type="primary", use_container_width=True):
        if st.session_state["step_idx"] < MAX_STEPS - 1:
            st.session_state["step_idx"] += 1

frame_idx = st.session_state["step_idx"]
cache = st.session_state["frame_cache"]
if frame_idx in cache:
    frame_data = cache[frame_idx]
    from_cache = True
else:
    frame_data = compute_simulation_step(frame_idx, MAX_STEPS, params)
    cache[frame_idx] = frame_data
    from_cache = False

with status_col:
    source_tag = "из кэша" if from_cache else "вычислен сейчас"
    st.info(
        f"Кадр **{frame_idx + 1} / {MAX_STEPS}** ({source_tag}) • "
        f"В кэше сохранено кадров: **{len(cache)}**"
    )

# ==================== ВЕРХНЯЯ ЧАСТЬ: PART 1 И PART 2 ====================
col_p1, col_p2 = st.columns(2, gap="large")

with col_p1:
    st.markdown("### Part 1 details — Кубик протона ($\Omega_p$)")
    st.image(st.session_state["preview_p1_png"], use_container_width=True)
    xpt, ypt, zpt, upt = frame_data["p1"]
    st.plotly_chart(
        make_soliton_fig(xpt, ypt, zpt, upt, lim=r1_fm * 1.1, title_str=f"Dynamic view in time (шаг {frame_idx + 1}/{MAX_STEPS})"),
        use_container_width=True,
        key="p1_dyn_chart",
    )

with col_p2:
    st.markdown("### Part 2 details — Кубик электрона ($\Omega_e$)")
    st.image(st.session_state["preview_p2_png"], use_container_width=True)
    xet, yet, zet, uet = frame_data["p2"]
    st.plotly_chart(
        make_soliton_fig(xet, yet, zet, uet, lim=r2_fm * 1.6, title_str=f"Dynamic view in time (шаг {frame_idx + 1}/{MAX_STEPS})"),
        use_container_width=True,
        key="p2_dyn_chart",
    )

# ==================== НИЖНИЙ ЦЕНТРАЛЬНЫЙ БЛОК: TRAJECTORY ====================
_, col_traj, _ = st.columns([0.12, 0.76, 0.12])
with col_traj:
    st.markdown("### Trajectory — Взаимное движение и дальняя магнитная корона ($\Omega_{\mathrm{far}}$)")
    (rpx, rpy, rpz), (rex, rey, rez) = frame_data["traj"]

    lim_t = float(max(np.max(np.abs(rex)), np.max(np.abs(rey)), np.max(np.abs(rez)), 600.0)) * 1.15
    ax_len = lim_t * 0.45
#---


#---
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
        template="plotly_dark",
        height=370,
        margin=dict(l=0, r=0, t=10, b=0),
        scene=dict(
            xaxis=dict(range=[-lim_t, lim_t], title="X (fm)"),
            yaxis=dict(range=[-lim_t, lim_t], title="Y (fm)"),
            zaxis=dict(range=[-lim_t, lim_t], title="Z (fm)"),
            aspectmode="cube",
        ),
    )
    st.plotly_chart(fig_traj, use_container_width=True, key="traj_3d_chart")
