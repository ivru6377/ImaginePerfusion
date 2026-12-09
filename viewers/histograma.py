import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


def histogram_viewer(volume,
                     title="MTT",
                     vmin=0,
                     vmax=100,
                     bins=100):

    # Máscara básica
    valid = volume[np.isfinite(volume)]
    valid = valid[valid >= 0]

    vmin_global, vmax_global = np.percentile(volume, [vmin, vmax])

    threshold = np.percentile(valid, 90)

    fig = plt.figure(figsize=(12, 6))

    ax_img = plt.subplot(121)
    ax_hist = plt.subplot(122)

    plt.subplots_adjust(bottom=0.15)

    slice_idx = volume.shape[0] // 2

    img = ax_img.imshow(
        volume[slice_idx],
        cmap="jet",
        vmin=vmin_global,
        vmax=vmax_global
    )

    mask = volume[slice_idx] > threshold

    overlay = ax_img.imshow(
        mask,
        cmap="Reds",
        alpha=0.35
    )

    ax_img.set_title(
        f"{title}\nSlice {slice_idx+1}/{volume.shape[0]}"
    )

    ax_img.axis("off")

    plt.colorbar(img, ax=ax_img)

    ax_hist.hist(valid, bins=bins)

    ax_hist.axvline(
        threshold,
        color="red",
        linestyle="--",
        linewidth=2
    )

    ax_hist.set_title("Histogram")
    ax_hist.set_xlabel(title)

    ax_slider = plt.axes([0.15, 0.05, 0.7, 0.03])

    slider = Slider(
        ax=ax_slider,
        label="Threshold",
        valmin=float(valid.min()),
        valmax=float(valid.max()),
        valinit=float(threshold)
    )

    def update_slice(new_idx):

        nonlocal slice_idx

        slice_idx = max(
            0,
            min(new_idx, volume.shape[0] - 1)
        )

        img.set_data(volume[slice_idx])

        overlay.set_data(
            volume[slice_idx] > slider.val
        )

        segmented = np.sum(volume > slider.val)

        ax_img.set_title(
            f"{title}\n"
            f"Slice {slice_idx+1}/{volume.shape[0]}\n"
            f"Voxels>{slider.val:.2f}: {segmented}"
        )

        fig.canvas.draw_idle()

    def update_threshold(val):

        overlay.set_data(
            volume[slice_idx] > val
        )

        segmented = np.sum(volume > val)

        ax_img.set_title(
            f"{title}\n"
            f"Slice {slice_idx+1}/{volume.shape[0]}\n"
            f"Voxels>{val:.2f}: {segmented}"
        )

        fig.canvas.draw_idle()

    def on_scroll(event):

        if event.inaxes == ax_img:

            if event.button == "up":
                update_slice(slice_idx + 1)

            elif event.button == "down":
                update_slice(slice_idx - 1)

    def on_key(event):

        if event.key in ["up", "right"]:
            update_slice(slice_idx + 1)

        elif event.key in ["down", "left"]:
            update_slice(slice_idx - 1)

    slider.on_changed(update_threshold)

    fig.canvas.mpl_connect(
        "scroll_event",
        on_scroll
    )

    fig.canvas.mpl_connect(
        "key_press_event",
        on_key
    )

    plt.show(block=False)