import numpy as np
import matplotlib.pyplot as plt
import math

def view_multiple_maps(volumes, titles, vmin=2, vmax=98):

    n = len(volumes)

    cols = min(3, n)
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
    axes = np.array(axes).reshape(-1)

    slice_idx = 0
    max_slices = min(vol.shape[0] for vol in volumes)

    # 🔹 unidades clínicas
    units = {
        "TTP": "s",
        "MTT": "s",
        "TMAX": "s",
        "CBV": "ml/100g",
        "CBF": "ml/100g/min"
    }

    percentiles = [
        np.percentile(vol, [vmin, vmax]) for vol in volumes
    ]

    images = []
    crosshair_lines = []

    # 🔹 estado del cursor
    cursor_x, cursor_y = None, None
    fixed = False  # 🔥 click para fijar

    for i in range(n):
        ax = axes[i]
        vmin_i, vmax_i = percentiles[i]

        img = ax.imshow(
            volumes[i][slice_idx],
            cmap='jet',
            vmin=vmin_i,
            vmax=vmax_i
        )

        unit = units.get(titles[i], "")
        ax.set_title(f"{titles[i]} ({unit})\nSlice 1/{max_slices}")
        ax.axis('off')

        # 🔹 colorbar
        cbar = fig.colorbar(img, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8)

        # 🔹 crosshair inicial (centro)
        h, w = volumes[i].shape[1:]
        cx, cy = w // 2, h // 2

        hline = ax.axhline(cy, color='white', linestyle='--', linewidth=0.8)
        vline = ax.axvline(cx, color='white', linestyle='--', linewidth=0.8)

        crosshair_lines.append((hline, vline))
        images.append(img)

    # ocultar ejes vacíos
    for j in range(n, len(axes)):
        axes[j].axis('off')

    # 🔹 texto valores
    text_box = fig.text(
        0.01, 0.01, "",
        fontsize=10,
        color="white",
        bbox=dict(facecolor='black', alpha=0.6)
    )

    # =========================
    # 🔧 FUNCIONES INTERNAS
    # =========================

    def update_slice(new_idx):
        nonlocal slice_idx
        slice_idx = max(0, min(new_idx, max_slices - 1))

        for i, img in enumerate(images):
            img.set_data(volumes[i][slice_idx])

            unit = units.get(titles[i], "")
            axes[i].set_title(
                f"{titles[i]} ({unit})\nSlice {slice_idx+1}/{max_slices}"
            )

        # mantener valores si está fijo
        if cursor_x is not None and cursor_y is not None:
            update_values(cursor_x, cursor_y)

        fig.canvas.draw_idle()

    def update_crosshair(x, y):
        for (hline, vline) in crosshair_lines:
            hline.set_ydata([y, y])  
            vline.set_xdata([x, x])  

    def update_values(x, y):
        values = []
        for i, vol in enumerate(volumes):
            if 0 <= y < vol.shape[1] and 0 <= x < vol.shape[2]:
                val = vol[slice_idx, y, x]
                unit = units.get(titles[i], "")
                values.append(f"{titles[i]}: {val:.2f} {unit}")
            else:
                values.append(f"{titles[i]}: ---")

        status = "FIXED" if fixed else "LIVE"
        text_box.set_text(f"[{status}] " + " | ".join(values))

    # =========================
    # 🎮 EVENTOS
    # =========================

    def on_mouse_move(event):
        nonlocal cursor_x, cursor_y

        if fixed:
            return  # 🔥 no actualizar si está fijado

        if event.inaxes is None:
            return

        if event.xdata is None or event.ydata is None:
            return

        x = int(event.xdata)
        y = int(event.ydata)

        h, w = volumes[0].shape[1:]
        x = max(0, min(x, w - 1))
        y = max(0, min(y, h - 1))

        cursor_x, cursor_y = x, y

        update_crosshair(x, y)
        update_values(x, y)

        fig.canvas.draw_idle()

    def on_click(event):
        nonlocal fixed, cursor_x, cursor_y

        if event.inaxes is None:
            return

        if event.xdata is None or event.ydata is None:
            return

        x = int(event.xdata)
        y = int(event.ydata)

        h, w = volumes[0].shape[1:]
        x = max(0, min(x, w - 1))
        y = max(0, min(y, h - 1))

        fixed = not fixed  # 🔥 toggle

        cursor_x, cursor_y = x, y
        update_crosshair(x, y)
        update_values(x, y)

        fig.canvas.draw_idle()

    def on_scroll(event):
        if event.button == 'up':
            update_slice(slice_idx + 1)
        elif event.button == 'down':
            update_slice(slice_idx - 1)

    def on_key(event):
        if event.key in ['up', 'right']:
            update_slice(slice_idx + 1)
        elif event.key in ['down', 'left']:
            update_slice(slice_idx - 1)

    # 🔹 conectar eventos
    fig.canvas.mpl_connect('motion_notify_event', on_mouse_move)
    fig.canvas.mpl_connect('button_press_event', on_click)
    fig.canvas.mpl_connect('scroll_event', on_scroll)
    fig.canvas.mpl_connect('key_press_event', on_key)

    # 🔹 inicializar en el centro
    h, w = volumes[0].shape[1:]
    init_x, init_y = w // 2, h // 2
    cursor_x, cursor_y = init_x, init_y

    update_crosshair(init_x, init_y)
    update_values(init_x, init_y)

    plt.tight_layout()
    plt.show()