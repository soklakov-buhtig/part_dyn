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

def generate_corona_field_lines(center_p, axis_p=None, r_max_fm=2200.0, n_loops=14, n_pts=70):
    """
    Генерирует 3D-пучок замкнутых вихревых силовых петель магнитной короны протона
    (аналог тёмно-фиолетовых дуг короны из ленточного рендера).
    """
    if axis_p is None:
        axis_p = np.array([0.0, 0.0, 1.0])
    axis_p = axis_p / max(float(np.linalg.norm(axis_p)), 1e-8)

    # Ортонормированный базис (e1, e2, axis_p)
    ref = np.array([1.0, 0.0, 0.0]) if abs(axis_p[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(axis_p, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis_p, e1)

    loops = []
    theta = np.linspace(0.06, np.pi - 0.06, int(n_pts))
    # Два пояса петель: внутренний плотный и внешний протяжённый (как в ленточной короне)
    radii_shells = [r_max_fm * 0.42, r_max_fm * 0.88]

    for s_idx, r_shell in enumerate(radii_shells):
        count = n_loops if s_idx == 1 else max(8, n_loops // 2)
        for k in range(count):
            phi = 2.0 * np.pi * (k / count) + 0.35 * s_idx
            # Лёгкая азимутальная закрутка потока (спиральность короны)
            twist = phi + 0.55 * np.cos(theta)
            r_curve = r_shell * (np.sin(theta) ** 2)

            local_x = r_curve * np.sin(theta) * np.cos(twist)
            local_y = r_curve * np.sin(theta) * np.sin(twist)
            local_z = r_curve * np.cos(theta)

            pts = (
                center_p[None, :]
                + local_x[:, None] * e1[None, :]
                + local_y[:, None] * e2[None, :]
                + local_z[:, None] * axis_p[None, :]
            )
            loops.append((pts[:, 0], pts[:, 1], pts[:, 2]))

    return loops
