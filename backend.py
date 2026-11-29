import numpy as np
from preprocessor import (
    build_domain_grid,
    init_trefoil_proton_field,
    init_torus_lepton_field,
)
from solver import step_mpbi_field, compute_coupled_trajectories
from postprocessor import extract_filament_ridge, render_static_preview_png


def build_initial_previews(r1_fm, r2_fm, m2, n2):
    """Создаёт статичные PNG-превью начального состояния (t = 0) для Part 1 и Part 2."""
    grid_p = build_domain_grid(r1_fm, N=22, box_scale=1.2)
    psi_p0 = init_trefoil_proton_field(grid_p, R0_fm=r1_fm, phase_t=0.0)
    xp0, yp0, zp0, up0 = extract_filament_ridge(psi_p0, grid_p, threshold=0.35)

    grid_e = build_domain_grid(r2_fm, N=22, box_scale=1.6)
    psi_e0 = init_torus_lepton_field(grid_e, R0_fm=r2_fm, m_tor=m2, n_pol=n2, phase_t=0.0)
    xe0, ye0, ze0, ue0 = extract_filament_ridge(psi_e0, grid_e, threshold=0.35)

    png_p1 = render_static_preview_png(
        xp0, yp0, zp0, up0, lim=r1_fm * 1.1, title_str="Preview (t = 0, стационарный каркас)"
    )
    png_p2 = render_static_preview_png(
        xe0, ye0, ze0, ue0, lim=r2_fm * 1.6, title_str=f"Preview (t = 0, узел ({m2},{n2}))"
    )
    return png_p1, png_p2


def compute_simulation_step(idx, max_steps, params):
    """Главный оркестратор одного шага динамики доменов Omega_p, Omega_e и Omega_far."""
    scenario = params["scenario"]
    r1_fm = params["r1_fm"]
    m2 = params["m2"]
    n2 = params["n2"]
    r2_fm = params["r2_fm"]
    r_start = params["r_start"]
    theta_deg = params["theta_deg"]
    v0_c = params["v0_c"]

    phase_k = 2.0 * np.pi * (idx / max_steps)

    # 1. Эволюция домена протона Omega_p
    grid_p = build_domain_grid(r1_fm, N=20, box_scale=1.2)
    psi_p = init_trefoil_proton_field(grid_p, R0_fm=r1_fm, phase_t=phase_k)
    psi_p, _ = step_mpbi_field(psi_p, grid_p, n_substeps=2)
    p1_data = extract_filament_ridge(psi_p, grid_p, threshold=0.35)

    # 2. Эволюция домена электрона Omega_e
    compress = 1.0 - 0.25 * (idx / max_steps) if "1s" in scenario else 1.0
    r2_cur = r2_fm * compress
    grid_e = build_domain_grid(r2_cur, N=20, box_scale=1.6)
    psi_e = init_torus_lepton_field(grid_e, R0_fm=r2_cur, m_tor=m2, n_pol=n2, phase_t=phase_k * 2.0)
    psi_e, _ = step_mpbi_field(psi_e, grid_e, n_substeps=2)
    p2_data = extract_filament_ridge(psi_e, grid_e, threshold=0.35)

    # 3. Взаимная траектория центров масс через дальнее поле короны Omega_far
    traj_data = compute_coupled_trajectories(
        scenario, r_start, theta_deg, v0_c, n_steps=max_steps
    )

    return {"p1": p1_data, "p2": p2_data, "traj": traj_data}
