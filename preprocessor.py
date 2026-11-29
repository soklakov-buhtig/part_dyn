import numpy as np


def build_domain_grid(R0_fm, N=24, box_scale=2.2):
    """Строит локальную 3D-сетку сопутствующего домена с поглощающей маской."""
    L_half = float(R0_fm) * float(box_scale)
    coords = np.linspace(-L_half, L_half, int(N))
    dx = coords[1] - coords[0]
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    r_box = np.sqrt(X**2 + Y**2 + Z**2)
    mask = np.exp(-np.maximum(r_box / (0.85 * L_half) - 0.75, 0.0) ** 2 * 6.0)
    return {
        "X": X, "Y": Y, "Z": Z,
        "dx": dx, "dV": dx ** 3,
        "L_half": L_half,
        "mask": mask, "boundary_mask": mask,
    }



def init_trefoil_proton_field(grid, R0_fm=0.841, lobe_amp=0.45, phase_t=0.0):
    """Инициализирует 3D-поле единого трёхлепесткового протона (ppm)."""
    X, Y, Z, mask = grid["X"], grid["Y"], grid["Z"], grid["mask"]
    R_base = float(R0_fm) * 0.55
    sigma = float(R0_fm) * 0.24

    t_c = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
    xc = R_base * (np.sin(t_c + phase_t) + lobe_amp * np.sin(2.0 * (t_c + phase_t)))
    yc = R_base * (np.cos(t_c + phase_t) - lobe_amp * np.cos(2.0 * (t_c + phase_t)))
    zc = R_base * (-np.sin(3.0 * (t_c + phase_t)))

    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    curve = np.stack([xc, yc, zc], axis=1)
    dist2 = np.sum((pts[:, None, :] - curve[None, :, :]) ** 2, axis=2)
    idx_min = np.argmin(dist2, axis=1)
    d_core = np.sqrt(dist2[np.arange(len(pts)), idx_min]).reshape(X.shape)
    t_near = t_c[idx_min].reshape(X.shape)

    amp = np.exp(-0.5 * (d_core / max(sigma, 1e-4)) ** 2) * mask
    phase = 2.0 * t_near + 3.0 * np.arctan2(Z, np.sqrt(X**2 + Y**2) + 1e-6)
    return (amp * np.exp(1j * phase)).astype(np.complex128)


def init_torus_lepton_field(grid, R0_fm=386.16, m_tor=2, n_pol=5, phase_t=0.0):
    """Инициализирует 3D-поле тороидально-полоидального вихря лептона (m, n)."""
    X, Y, Z, mask = grid["X"], grid["Y"], grid["Z"], grid["mask"]
    sigma = float(R0_fm) * 0.28
    rho = np.sqrt(X**2 + Y**2)
    d_core = np.sqrt((rho - float(R0_fm)) ** 2 + Z**2)
    phi = np.arctan2(Y, X)
    theta = np.arctan2(Z, rho - float(R0_fm))

    amp = np.exp(-0.5 * (d_core / max(sigma, 1e-4)) ** 2) * mask
    phase = float(m_tor) * phi + float(n_pol) * theta + float(phase_t)
    return (amp * np.exp(1j * phase)).astype(np.complex128)

