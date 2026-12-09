import matplotlib.pyplot as plt
from matplotlib.widgets import Button  
from matplotlib.patches import Rectangle
import numpy as np
import SimpleITK as sitk
import os

def manual_mask_edition(mask, mask_path, vmin=0, vmax=100):
    """
    Interactive mask editor for manual painting and erasing.
    Displays the 3D mask with tools to paint (set to 1) or erase (set to 0) using a 3x3 brush.
    Supports slice navigation via scroll wheel or arrow keys.
    Shows a brush silhouette (outline) that follows the cursor.
    
    Parameters:
        - mask: 3D numpy array representing the brain mask (modified in-place and returned)
        - vmin (int, optional): Lower percentile for intensity scaling.
        - vmax (int, optional): Upper percentile for intensity scaling.
    
    Returns:
        - Edited mask: The modified 3D numpy array.
    
    Controls:
        - Paint/Erase buttons: Toggle between painting (1) and erasing (0).
        - Left-click and drag: Paint or erase with 3x3 brush.
        - Mouse wheel: Navigate through slices.
        - Arrow keys: Navigate through slices.
    """
    
    # Initialize current slice
    current_slice = 0
    
    # Determine scaling for the mask
    mask_vmin, mask_vmax = np.percentile(mask, [vmin, vmax])
    
    # Create figure with single subplot and space for buttons
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Mode variable: True for paint (1), False for erase (0)
    paint_mode = True
    
    dragging = False  # Track if we're currently dragging to paint
    
    def update_display(new_slice=None):
        """Update the displayed slice"""
        nonlocal current_slice
        if new_slice is not None:
            current_slice = max(0, min(new_slice, mask.shape[0] - 1))
        
        # Update display
        mask_display.set_data(mask[current_slice])
        ax.set_title(f"Manual Mask Edition\nSlice {current_slice+1}/{mask.shape[0]}\nMode: {'Paint' if paint_mode else 'Erase'}")
        fig.canvas.draw_idle()
    
    def on_scroll(event):
        """Handle scroll events to navigate through slices"""
        if event.inaxes == ax:
            if event.button == 'up':
                update_display(new_slice=current_slice + 1)
            elif event.button == 'down':
                update_display(new_slice=current_slice - 1)
    
    def on_key(event):
        """Handle key press events to navigate through slices"""
        if event.key == 'up' or event.key == 'right':
            update_display(new_slice=current_slice + 1)
        elif event.key == 'down' or event.key == 'left':
            update_display(new_slice=current_slice - 1)
    
    # Display the first slice
    mask_display = ax.imshow(mask[current_slice], cmap=plt.cm.gray, vmin=mask_vmin, vmax=mask_vmax)
    ax.set_axis_off()
    
    # Create brush silhouette rectangle patch
    brush_size = 3  # Half-size for 3x3 brush
    brush_rect = Rectangle((0, 0), 2 * brush_size + 1, 2 * brush_size + 1, 
                           linewidth=2, edgecolor='green', facecolor='none', 
                           visible=False, alpha=0.8)
    ax.add_patch(brush_rect)
    
    # Add buttons for mode switching
    button_ax_paint = plt.axes([0.3, 0.02, 0.15, 0.05])
    button_ax_erase = plt.axes([0.55, 0.02, 0.15, 0.05])
    paint_button = Button(button_ax_paint, 'Paint (1)')
    erase_button = Button(button_ax_erase, 'Erase (0)')
    
    def set_paint_mode(event):
        nonlocal paint_mode
        paint_mode = True
        brush_rect.set_edgecolor('green')
        update_display()  # Update title
    
    def set_erase_mode(event):
        nonlocal paint_mode
        paint_mode = False
        brush_rect.set_edgecolor('red')
        update_display()  # Update title
    
    paint_button.on_clicked(set_paint_mode)
    erase_button.on_clicked(set_erase_mode)
    
    # Mouse click handlers
    def on_button_press(event):
        nonlocal dragging
        if event.inaxes == ax and event.button == 1:  # Left-click down
            dragging = True
            apply_brush(event)  # Apply brush immediately on press
    
    def on_button_release(event):
        nonlocal dragging
        if event.button == 1:  # Left-click up
            dragging = False
    
    def on_motion_with_silhouette(event):
        """Update brush silhouette as mouse moves and handle painting while dragging"""
        nonlocal dragging
        
        # Update silhouette position if mouse is over axes
        if event.inaxes == ax:
            x_click, y_click = event.xdata, event.ydata
            if x_click is not None and y_click is not None:
                x_idx = int(round(x_click))
                y_idx = int(round(y_click))
                
                # Position rectangle with center at click
                rect_x = x_idx - brush_size - 0.5
                rect_y = y_idx - brush_size - 0.5
                brush_rect.set_xy((rect_x, rect_y))
                brush_rect.set_visible(True)
                fig.canvas.draw_idle()
                
                # Continue painting if dragging
                if dragging:
                    apply_brush(event)
        else:
            brush_rect.set_visible(False)
            fig.canvas.draw_idle()
    
    def apply_brush(event):
        """Helper to apply the 3x3 brush at the event location"""
        x_click, y_click = event.xdata, event.ydata
        if x_click is None or y_click is None:
            return
        
        # Convert to integer indices
        x_idx = int(round(x_click))
        y_idx = int(round(y_click))
        
        # Define brush bounds, clamped to array size
        x_start = max(0, x_idx - brush_size)
        x_end = min(mask.shape[2], x_idx + brush_size + 1)
        y_start = max(0, y_idx - brush_size)
        y_end = min(mask.shape[1], y_idx + brush_size + 1)
        
        # Apply paint or erase
        value = 1 if paint_mode else 0
        mask[current_slice, y_start:y_end, x_start:x_end] = value
        
        # Refresh display
        update_display()
    
    # Connect event handlers
    fig.canvas.mpl_connect('scroll_event', on_scroll)
    fig.canvas.mpl_connect('key_press_event', on_key)
    fig.canvas.mpl_connect('button_press_event', on_button_press)
    fig.canvas.mpl_connect('button_release_event', on_button_release)
    fig.canvas.mpl_connect('motion_notify_event', on_motion_with_silhouette)

    # Initialize display
    update_display()
    
    # Adjust layout for buttons
    plt.subplots_adjust(bottom=0.1)
    
    plt.show()

    # Convert numpy array to SimpleITK image and save
    mask_sitk = sitk.GetImageFromArray(mask.astype(np.uint8))
    sitk.WriteImage(mask_sitk, mask_path)
    
    # Return the edited mask
    return mask