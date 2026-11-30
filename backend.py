import numpy as np
from preprocessor import (
    build_domain_grid,
    init_borromean_proton_field,
    init_trefoil_proton_field,
    init_torus_lepton_field,
)

#from solver import step_mpbi_field, compute_coupled_trajectories
#from solver import init_wave_velocity, step_mpbi_wave, compute_coupled_trajectories
from solver import init_wave_velocity, step_mpbi_wave, init_trajectory_state, step_coupled_trajectories, trace_far_field_corona, extract_multipole_moments, get_cube_orientation_matrix, build_stitched_external_grid
from constants import DEFAULT_MEDIUM
from postprocessor import extract_filament_ridge, render_static_preview_png


def build_initial_previews(r1_fm, r2_fm, m2, n2, p1_type="Борромео"):
    """Создаёт статичные PNG-превью начального состояния (t = 0) для Part 1 и Part 2."""
    grid_p = build_domain_grid(r1_fm, N=22, box_scale=1.2)
    psi_p0 = (
        init_trefoil_proton_field(grid_p, R0_fm=r1_fm, phase_t=0.0)
        if "трилистник" in p1_type
        else init_borromean_proton_field(grid_p, R0_fm=r1_fm)
    )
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


def compute_simulation_step(idx, max_steps, params, prev_frame=None):
    """
    Честная непрерывная эволюция: кадр idx продолжает интегрировать 3D-поля
    (psi_p, psi_e) с состояния prev_frame (кадра idx - 1) без пересоздания с нуля.
    """
    p1_type = params.get("p1_type", "Борромео")

    scenario = params["scenario"]
    r1_fm = params["r1_fm"]
    m2 = params["m2"]
    n2 = params["n2"]
    r2_fm = params["r2_fm"]
    r_start = params["r_start"]
    theta_deg = params["theta_deg"]
    v0_c = params["v0_c"]
    N_grid = 22 if "Облако" in params["grid_mode"] else 48

    if idx == 0 or prev_frame is None:
        grid_p = build_domain_grid(r1_fm, N=N_grid, box_scale=1.3)
#        psi_p = init_trefoil_proton_field(grid_p, R0_fm=r1_fm, phase_t=0.0)
        psi_p = (
    init_trefoil_proton_field(grid_p, R0_fm=r1_fm, phase_t=0.0)
    if "трилистник" in p1_type
    else init_borromean_proton_field(grid_p, R0_fm=r1_fm)
)

        dpsi_p = init_wave_velocity(psi_p, grid_p, omega_sign=1.0)

        grid_e = build_domain_grid(r2_fm, N=N_grid, box_scale=1.6)
        psi_e = init_torus_lepton_field(grid_e, R0_fm=r2_fm, m_tor=m2, n_pol=n2, phase_t=0.0)
        dpsi_e = init_wave_velocity(psi_e, grid_e, omega_sign=1.0)

        traj_state = init_trajectory_state(scenario, r_start, theta_deg, v0_c)
        chi_p, chi_e = 0.0, 0.0
    else:
        st_prev = prev_frame["state"]
        grid_p, psi_p, dpsi_p = st_prev["grid_p"], st_prev["psi_p"], st_prev["dpsi_p"]
        grid_e, psi_e, dpsi_e = st_prev["grid_e"], st_prev["psi_e"], st_prev["dpsi_e"]

        rp_last = prev_frame["traj_state"]["rp"][-1]
        re_last = prev_frame["traj_state"]["re"][-1]
        dist_pe = float(np.linalg.norm(re_last - rp_last))
        corona_coupling = 1.0 / max(dist_pe, 50.0)


        rp_prev = prev_frame["traj_state"]["rp"][-1]
        re_prev = prev_frame["traj_state"]["re"][-1]
        ve_prev = prev_frame["traj_state"]["ve"]
        rot_e = get_cube_orientation_matrix(ve_prev)
        mu_p_now, Q_p_now = extract_multipole_moments(psi_p, grid_p)
        mu_e_now, Q_e_now = extract_multipole_moments(psi_e, grid_e)

        psi_ext_for_e = build_stitched_external_grid(
            grid_e, re_prev, rot_e, rp_prev, mu_p_now, Q_p_now, r1_fm
        )
        psi_ext_for_p = build_stitched_external_grid(
            grid_p, rp_prev, np.eye(3), re_prev, mu_e_now, Q_e_now, r2_fm
        )

        psi_p, dpsi_p, chi_p = step_mpbi_wave(
            psi_p, dpsi_p, grid_p,
            ext_coupling=0.0, n_substeps=5, psi_ext=psi_ext_for_p
        )
        psi_e, dpsi_e, chi_e = step_mpbi_wave(
            psi_e, dpsi_e, grid_e,
            ext_coupling=corona_coupling, n_substeps=5, psi_ext=psi_ext_for_e
        )


        
 #       psi_p, dpsi_p, chi_p = step_mpbi_wave(psi_p, dpsi_p, grid_p, ext_coupling=0.0, n_substeps=5)
 #       psi_e, dpsi_e, chi_e = step_mpbi_wave(psi_e, dpsi_e, grid_e, ext_coupling=corona_coupling, n_substeps=5)

        traj_state = step_coupled_trajectories(
            prev_frame["traj_state"], psi_p, grid_p, psi_e, grid_e, scenario, medium=DEFAULT_MEDIUM
        )       
#        traj_state = step_coupled_trajectories(
#            prev_frame["traj_state"], psi_p, grid_p, psi_e, grid_e, scenario
#        )

    rp_arr = np.array(traj_state["rp"])
    re_arr = np.array(traj_state["re"])
    lim_box = max(float(r_start) * 4.0, float(r2_fm) * 4.0)
    corona_data = trace_far_field_corona(
        rp_arr[-1], psi_p, grid_p, re_arr[-1], psi_e, grid_e, r_bound=lim_box * 0.85
    )

    traj_data = (
        (rp_arr[:, 0], rp_arr[:, 1], rp_arr[:, 2]),
        (re_arr[:, 0], re_arr[:, 1], re_arr[:, 2]),
    )

    p1_data = extract_filament_ridge(psi_p, grid_p, threshold=0.35)
    p2_data = extract_filament_ridge(psi_e, grid_e, threshold=0.35)

    return {
        "p1": p1_data,
        "p2": p2_data,
        "traj": traj_data,
        "traj_state": traj_state,
        "chi": (chi_p, chi_e),
        "state": {
            "grid_p": grid_p, "psi_p": psi_p, "dpsi_p": dpsi_p,
            "grid_e": grid_e, "psi_e": psi_e, "dpsi_e": dpsi_e,
        },
        "corona": corona_data
    }
