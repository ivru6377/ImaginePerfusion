import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RectangleSelector, Slider
import numpy as np

def artery_selector(ctc_volumes, volume_list):
    """
    Interactive tool to select a region of interest (ROI) for arterial input function (AIF) candidates.
    Displays the 4D contrast time curve (CTC) volumes and allows the user to draw a rectangle around the artery region.
    
    Parameters:
        - ctc_volumes: 4D numpy array of contrast time curve volumes (shape: [slices, height, width, time])
        - volume_list: List of original volumes for reference during selection.
    
    Returns:
        - artery_roi: Tuple (x_min, x_max, y_min, y_max, z_min, z_max) defining the selected ROI
    
    Controls:
        - Mouse wheel: Navigate through time points
        - Slider: Navigate through slices
        - Arrow keys: Navigate through time points
        - Drag rectangle on the image to select artery region
        - "Confirm Selection" button: Save the selected ROI and close
    """
    
    # Convert to consistent format for navigation
    img_list = ctc_volumes if isinstance(ctc_volumes, list) else [ctc_volumes[:, :, :, t] for t in range(ctc_volumes.shape[-1])]
    
    # Initial indices
    current_time_idx = 0
    current_slice_idx = img_list[0].shape[0] // 2
    
    # Get dimensions from first image
    img_array = np.array(img_list[0])
    num_slices = img_array.shape[0]
    
    # Store data to determine the global vmin, vmax
    all_values = []
    for img in img_list:
        all_values.extend(np.array(img).flatten())
    
    vmin_global, vmax_global = np.percentile(all_values, [1, 99])
    
    # Store for ROI selection
    selected_roi = {'rect': None, 'confirmed': False}
    
    def update_display(new_time_idx=None, new_slice_idx=None):
        """Update the displayed images based on new time or slice indices."""
        nonlocal current_time_idx, current_slice_idx
        
        if new_time_idx is not None:
            current_time_idx = max(0, min(new_time_idx, len(img_list) - 1))
        if new_slice_idx is not None:
            current_slice_idx = max(0, min(new_slice_idx, num_slices - 1))
        
        # Update slice display
        current_slice_data = img_list[current_time_idx][current_slice_idx, :, :]
        img_slice.set_data(current_slice_data)
        ax_slice.set_title(f"Slice {current_slice_idx+1}/{num_slices} (Timepoint {current_time_idx+1}/{len(img_list)})\n"
                          f"Draw rectangle around artery, then click 'Confirm'")
        
        # Draw the selected rectangle if it exists
        if selected_roi['rect'] is not None:
            x_min, x_max, y_min, y_max = selected_roi['rect']
            rect_patch = plt.Rectangle((x_min, y_min), x_max - x_min, y_max - y_min,
                                       linewidth=2, edgecolor='red', facecolor='none', alpha=0.8)
            ax_slice.clear()
            ax_slice.imshow(current_slice_data, cmap=plt.cm.gray, vmin=vmin_global, vmax=vmax_global)
            ax_slice.add_patch(rect_patch)
            ax_slice.set_title(f"Slice {current_slice_idx+1}/{num_slices} (Timepoint {current_time_idx+1}/{len(img_list)})\n"
                              f"ROI Selected: ({x_min:.0f}, {y_min:.0f}) to ({x_max:.0f}, {y_max:.0f})")
        else:
            img_slice.set_data(current_slice_data)
            ax_slice.set_title(f"Slice {current_slice_idx+1}/{num_slices} (Timepoint {current_time_idx+1}/{len(img_list)})\n"
                              f"Draw rectangle around artery, then click 'Confirm'")
        
        fig.canvas.draw_idle()
    
    def on_scroll(event):
        """Handle mouse wheel events to navigate through time points."""
        if event.inaxes == ax_slice:
            if event.button == 'up':
                update_display(new_time_idx=current_time_idx + 1)
            elif event.button == 'down':
                update_display(new_time_idx=current_time_idx - 1)
    
    def on_key(event):
        """Handle key press events to navigate through time points."""
        if event.key == 'up' or event.key == 'right':
            update_display(new_time_idx=current_time_idx + 1)
        elif event.key == 'down' or event.key == 'left':
            update_display(new_time_idx=current_time_idx - 1)
    
    def on_slice_slider_change(val):
        """Handle slice slider changes."""
        new_slice = int(val)
        update_display(new_slice_idx=new_slice)
    
    def on_select(eclick, erelease):
        """Callback for rectangle selection."""
        x_min = min(eclick.xdata, erelease.xdata)
        x_max = max(eclick.xdata, erelease.xdata)
        y_min = min(eclick.ydata, erelease.ydata)
        y_max = max(eclick.ydata, erelease.ydata)
        
        selected_roi['rect'] = (int(x_min), int(x_max), int(y_min), int(y_max))
        update_display()
    
    def on_confirm_click(event):
        """Callback for confirm button."""
        if selected_roi['rect'] is None:
            print("Please select a region first by drawing a rectangle on the image.")
            return
        
        selected_roi['confirmed'] = True
        plt.close(fig)
    
    # Create figure
    fig = plt.figure(figsize=(14, 8))
    
    # Create subplot for the slice
    ax_slice = plt.subplot(1, 1, 1)
    
    # Display initial slice
    current_slice_data = img_list[current_time_idx][current_slice_idx, :, :]
    img_slice = ax_slice.imshow(current_slice_data, cmap=plt.cm.gray, vmin=vmin_global, vmax=vmax_global)
    ax_slice.set_title(f"Slice {current_slice_idx+1}/{num_slices} (Timepoint {current_time_idx+1}/{len(img_list)})\n"
                      f"Draw rectangle around artery, then click 'Confirm'")
    
    # Create rectangle selector
    rect_selector = RectangleSelector(
        ax_slice,
        on_select,
        useblit=True,
        button=[1],  # Left mouse button
        minspanx=5,
        minspany=5,
        spancoords='pixels',
        interactive=True,
        props=dict(edgecolor='red', facecolor='none', linewidth=2, alpha=0.8)
    )
    
    # Create slider for slice navigation
    ax_slider = plt.axes([0.2, 0.05, 0.6, 0.03])
    slider_slice = plt.Slider(ax_slider, 'Slice', 0, num_slices - 1, valinit=current_slice_idx, valstep=1)
    slider_slice.on_changed(on_slice_slider_change)
    
    # Create confirm button
    ax_button = plt.axes([0.75, 0.05, 0.15, 0.05])
    button_confirm = Button(ax_button, 'Confirm Selection')
    button_confirm.on_clicked(on_confirm_click)
    
    # Connect event handlers
    fig.canvas.mpl_connect('scroll_event', on_scroll)
    fig.canvas.mpl_connect('key_press_event', on_key)
    
    plt.tight_layout(rect=[0, 0.1, 1, 1])
    plt.show()
    
    # Extract final ROI with slice information
    if selected_roi['confirmed'] and selected_roi['rect'] is not None:
        x_min, x_max, y_min, y_max = selected_roi['rect']
        # Get z range (use central slices around current selection for more robust detection)
        z_range = 5  # Include ±5 slices around current slice
        z_min = max(0, current_slice_idx - z_range)
        z_max = min(num_slices - 1, current_slice_idx + z_range)
        
        artery_roi = {
            'x_min': int(x_min),
            'x_max': int(x_max),
            'y_min': int(y_min),
            'y_max': int(y_max),
            'z_min': z_min,
            'z_max': z_max,
            'slice_selected': current_slice_idx
        }
        
        print(f"Artery ROI selected: X({artery_roi['x_min']}-{artery_roi['x_max']}), "
              f"Y({artery_roi['y_min']}-{artery_roi['y_max']}), Z({artery_roi['z_min']}-{artery_roi['z_max']})")
        
        return artery_roi
    else:
        print("No ROI selected. Returning None.")
        return None