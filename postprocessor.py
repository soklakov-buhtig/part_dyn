import io
import numpy as np
import matplotlib.pyplot as plt


def extract_filament_ridge(psi, grid, threshold=0.35, max_pts=280):
    """Извлекает 3D-линию хребта высокой плотности поля для лёгкой визуализации в Plotly."""
    u = np.abs(psi) ** 2
    u_max = float(np.max(u))
    if u_max <= 0:
        return np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1)

    idx = np.argwhere(u >= threshold * u_max)
    if len(idx) == 0:
        idx = np.argwhere(u >= 0.1 * u_max)

    X, Y, Z = grid["X"], grid["Y"], grid["Z"]
    x = X[idx[:, 0], idx[:, 1], idx[:, 2]]
    y = Y[idx[:, 0], idx[:, 1], idx[:, 2]]
    z = Z[idx[:, 0], idx[:, 1], idx[:, 2]]
    val = u[idx[:, 0], idx[:, 1], idx[:, 2]] / u_max
    phi = np.angle(psi[idx[:, 0], idx[:, 1], idx[:, 2]])

    order = np.argsort(phi)
    x, y, z, val = x[order], y[order], z[order], val[order]
    if len(x) > max_pts:
        stride = max(1, len(x) // max_pts)
        x, y, z, val = x[::stride], y[::stride], z[::stride], val[::stride]
    return x, y, z, val


def render_static_preview_png(x, y, z, u, lim, title_str):
    """Рендерит статичную PNG-картинку начального состояния (t = 0) без нагрузки на WebGL."""
    fig = plt.figure(figsize=(4.2, 3.0), dpi=120, facecolor="#0e1117")
    ax = fig.add_subplot(111, projection="3d", facecolor="#0e1117")
    ax.scatter(x, y, z, c=u, cmap="turbo", s=18, alpha=0.95)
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

def generate_corona_field_lines(center_p, pos_e=None, axis_p=None, r_max_fm=1600.0, n_loops=18, n_pts=96):
    """
    Генерирует 3D-пучок замкнутых вихревых силовых петель магнитной короны протона
    с учётом обратной деформации (магнитного захвата и обволакивания) от поля электрона pos_e.
    """
    if axis_p is None:
        axis_p = np.array([0.0, 0.0, 1.0])
    axis_p = axis_p / max(float(np.linalg.norm(axis_p)), 1e-8)

#    ref = np.array([1.0, 0.0, 0.0]) if abs(axis_p) < 0.9 else np.array([0.0, 1.0, 0.0])
    ref = np.array([1.0, 0.0, 0.0]) if abs(float(axis_p[0])) < 0.9 else np.array([0.0, 1.0, 0.0])

    e1 = np.cross(axis_p, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis_p, e1)

    loops = []
    theta = np.linspace(0.03, np.pi - 0.03, int(n_pts))
    shells = [
        (r_max_fm * 0.28, max(8, n_loops // 2), "rgba(180, 95, 255, 0.52)", 3.5),
        (r_max_fm * 0.58, n_loops, "rgba(130, 65, 245, 0.34)", 2.8),
        (r_max_fm * 0.92, n_loops, "rgba(85, 45, 210, 0.20)", 2.2),
    ]

    for s_idx, (r_shell, count, color_rgba, width_px) in enumerate(shells):
        for k in range(count):
            phi = 2.0 * np.pi * (k / count) + 0.42 * s_idx
            lobe_mod = 1.0 + 0.18 * np.cos(3.0 * phi)
            twist = phi + (0.85 - 0.2 * s_idx) * np.cos(theta)
            r_curve = r_shell * lobe_mod * (np.sin(theta) ** 2.2)

            local_x = r_curve * np.sin(theta) * np.cos(twist)
            local_y = r_curve * np.sin(theta) * np.sin(twist)
            local_z = r_shell * (0.95 + 0.12 * np.cos(3.0 * phi)) * np.cos(theta)

            pts = (
                center_p[None, :]
                + local_x[:, None] * e1[None, :]
                + local_y[:, None] * e2[None, :]
                + local_z[:, None] * axis_p[None, :]
            )

            # Учёт влияния электрона: втягивание и вихревое обволакивание ближайших петель короны
            line_col = color_rgba
            line_w = width_px
            if pos_e is not None:
                diff = pos_e[None, :] - pts
                dist_e = np.linalg.norm(diff, axis=1, keepdims=True)
                min_dist = float(np.min(dist_e))
                r_inf = 950.0
                weight = np.exp(-0.5 * (dist_e / r_inf) ** 2) * (np.sin(theta)[:, None] ** 0.5)
                swirl = np.cross(axis_p[None, :], diff)
                pts = pts + 0.68 * weight * diff + 0.35 * weight * swirl

                # Подсвечиваем петли короны, которые сейчас образовали магнитный мост с электроном
                if min_dist < 650.0:
                    line_col = "rgba(0, 230, 255, 0.75)"
                    line_w = width_px + 1.4

            loops.append((pts[:, 0], pts[:, 1], pts[:, 2], line_col, line_w))

    return loops

def make_wireframe_cube_edges(center, half_size, dir_vec=None):
    """Возвращает списки (xs, ys, zs) для 12 рёбер каркасного куба, повёрнутого вдоль dir_vec."""
    cx, cy, cz = map(float, center)
    h = float(half_size)

    if dir_vec is not None and float(np.linalg.norm(dir_vec)) > 1e-8:
        ez = np.asarray(dir_vec, dtype=float)
        ez /= np.linalg.norm(ez)
        ref = np.array([1.0, 0.0, 0.0]) if abs(float(ez[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
        ex = np.cross(ez, ref)
        ex /= np.linalg.norm(ex)
        ey = np.cross(ez, ex)
        R = np.column_stack([ex, ey, ez])
    else:
        R = np.eye(3)

    corners_local = np.array([
        [-h, -h, -h], [h, -h, -h], [h, h, -h], [-h, h, -h],
        [-h, -h,  h], [h, -h,  h], [h, h,  h], [-h, h,  h],
    ])
    c = corners_local @ R.T + np.array([cx, cy, cz])

    pairs = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    xs, ys, zs = [], [], []
    for i, j in pairs:
        xs.extend([float(c[i, 0]), float(c[j, 0]), None])
        ys.extend([float(c[i, 1]), float(c[j, 1]), None])
        zs.extend([float(c[i, 2]), float(c[j, 2]), None])
    return xs, ys, zs
