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

