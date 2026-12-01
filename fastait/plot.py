import torch
import numpy as np
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import ipywidgets
from IPython.display import display

from .metrics import boundary as defect_boundary
from .metrics import snr_regions


def _display_array(images):
    if torch.is_tensor(images):
        return images.detach().cpu().numpy()
    return images


def _display_mask(mask):
    mask = _display_array(mask)
    if mask.dtype == np.bool_:
        return mask.astype(np.uint8) * 255
    return mask


def show(images: torch.Tensor, **kwargs):
    """
    Display images interactively with a slider to navigate through them.
    Parameters:
        images (torch.Tensor): A 2D or 3D tensor of images. If 2D, treated as a single image. 
            If 3D, shape should be (N, H, W).
        **kwargs: Additional keyword arguments for plt.imshow().
    """
    if images.ndim == 2:
        images = images[None]
    elif images.ndim != 3:
        raise ValueError("Input images tensor must be 2D or 3D (N, H, W)")
    
    plt.ioff()
    
    slider = ipywidgets.IntSlider(orientation='horizontal', value=0, min=0, max=images.shape[0]-1)
    slider.layout.margin = '0px 0% 0px 0%'
    slider.layout.width = '100%'
    
    fig, ax = plt.subplots()
    fig.canvas.header_visible = False
    
    img_display = ax.imshow(_display_array(images[0]), interpolation='none', **kwargs)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.axis('off')
    
    def update_image(index):
        """
        Update the displayed image and its color limits when the slider changes.

        Parameters:
            index (object): Widget change event whose 'new' attribute is the image index.
        """
        frame = _display_array(images[index.new])
        img_display.set_data(frame)
        img_display.set_clim(vmin=frame.min(), vmax=frame.max())
        fig.canvas.draw_idle()
    
    slider.observe(update_image, names='value')
    footer = slider if images.shape[0] > 1 else None
    
    app = ipywidgets.AppLayout(center=fig.canvas, footer=footer, pane_heights=[0, 10, 1])
    display(app)

def plot_image_grid(images, num_images=18, images_per_row=6, fig_width=20, row_height=3, 
                    start_index=0, step=10, **kwargs):
    """
    Plot a grid of images.

    Parameters:
        images (tensor or array): Collection of images (assumed indexable like images[i]).
        num_images (int): Number of images to display.
        images_per_row (int): Number of images per row in the grid.
        fig_width (float): Figure width in inches.
        row_height (float): Height per row in inches.
        start_index (int): Starting index offset for the images.
        step (int): Step size between selected images.
        **kwargs: Additional keyword arguments for plt.imshow().
    """
    indices = [start_index + i * step for i in range(min(num_images, len(images) - start_index))]
    indices = [index for index in indices if -len(images) <= index < len(images)]
    if not indices:
        raise ValueError("num_images must be positive and within the range of available images.")

    # Select the grid on the source device before copying its frames to CPU.
    frames = _display_array(images[indices]) if torch.is_tensor(images) else [
        images[index] for index in indices
    ]
    num_images = len(indices)
    nrows = (num_images + images_per_row - 1) // images_per_row
    fig, axes = plt.subplots(nrows, images_per_row, figsize=(fig_width, row_height * nrows),
                             squeeze=False)
    fig.canvas.header_visible = False

    axes = axes.flatten()
    for ax, index, frame in zip(axes, indices, frames):
        ax.imshow(frame, **kwargs)
        ax.set_title(f'Image {index}')
        ax.axis('off')

    # Hide unused axes
    for j in range(num_images, len(axes)):
        axes[j].axis('off')
    
    plt.tight_layout()
    plt.show()


def region_outline(ax, region, color, linestyle):
    # Padding keeps contours visible when a region touches the ROI boundary.
    """
    Draw the boundary of a region, including edges touching the ROI border.

    Parameters:
        ax (matplotlib.axes.Axes): Axes on which to draw the contour.
        region (numpy.ndarray): Boolean mask of shape (H, W).
        color (color): Matplotlib color for the boundary.
        linestyle (str): Boundary style, such as 'solid', 'dashed', or 'dotted'.
    """
    padded = np.pad(region.astype(float), 1)
    ax.contour(np.arange(-1, region.shape[1] + 1),
               np.arange(-1, region.shape[0] + 1), padded,
               levels=[0.5], colors=[color], linestyles=linestyle, linewidths=1)


def _draw_defect_id(ax, defect_id, signal, color):
    rows, cols = np.nonzero(signal)
    ax.text(
        cols.mean(), max(rows.min() - 4, 0), str(defect_id),
        color='red', weight='bold', ha='center', va='center', fontsize=10,
        bbox=dict(boxstyle='circle,pad=0.15', facecolor='white', edgecolor=color),
    )


def show_defects(mask, defects):
    """Show the input mask beside the colored, numbered defects.

    The mask can be a NumPy array or tensor. Defects are indexed by ID as in
    EvaluationContext.defects, with a nonempty boolean mask per ID.
    """
    mask = _display_mask(mask)
    fig, (ax_mask, ax_defects) = plt.subplots(
        1, 2, figsize=(12, 6), sharex=True, sharey=True
    )
    fig.canvas.header_visible = False

    ax_mask.imshow(mask, cmap='gray', vmin=0, vmax=255, interpolation='none')
    ax_mask.set_axis_off()
    ax_mask.set_title('Original mask')

    _draw_detected_defects(ax_defects, mask, defects)
    fig.tight_layout()
    plt.show()


def _draw_detected_defects(ax, mask, defects):
    mask = _display_mask(mask)
    ax.imshow(mask, cmap='gray', vmin=0, vmax=255, interpolation='none')
    colors = plt.get_cmap('tab20')
    for index, (defect_id, defect) in enumerate(defects.items()):
        color = colors(index % colors.N)
        signal = _display_array(defect['mask'])
        region_outline(ax, signal, color, 'solid')
        _draw_defect_id(ax, defect_id, signal, color)

    ax.set_xlim(-0.5, mask.shape[1] - 0.5)
    ax.set_ylim(mask.shape[0] - 0.5, -0.5)
    ax.set_title('Detected defects')
    ax.set_axis_off()


def draw_defect_regions(ax, mask, defects):
    """
    Display a grayscale mask with defect IDs, boundaries, and noise rings.

    Parameters:
        ax (matplotlib.axes.Axes): Axes on which to draw the mask and overlays.
        mask (numpy.ndarray or torch.Tensor): Boolean or grayscale mask of shape (H, W).
        defects (list[dict]): Defects with 'id' and boolean masks named 'signal',
            'transient', 'noise', and 'sound_outer'. The signal must be nonempty.
    """
    mask = _display_mask(mask)
    ax.imshow(mask, cmap='gray', vmin=0, vmax=255, interpolation='none')
    region_colors = plt.get_cmap('tab20')
    for index, defect in enumerate(defects):
        color = region_colors(index % 20)
        overlay = np.zeros((*mask.shape, 4))
        overlay[defect['noise']] = (*color[:3], 0.3)
        ax.imshow(overlay, interpolation='none')
        region_outline(ax, defect['signal'], color, 'solid')
        region_outline(ax, defect['signal'] | defect['transient'], color, 'dashed')
        region_outline(ax, defect['sound_outer'], color, 'dotted')

        _draw_defect_id(ax, defect['id'], defect['signal'], color)

    ax.set_xlim(-0.5, mask.shape[1] - 0.5)
    ax.set_ylim(mask.shape[0] - 0.5, -0.5)
    ax.set_title('Defect IDs and regions - ROI\nSignal: defect | Noise: colored sound ring')
    ax.legend(handles=[
        Line2D([0], [0], color='gray', linestyle='solid', label='Signal boundary'),
        Line2D([0], [0], color='gray', linestyle='dashed', label='Exclusion boundary'),
        Line2D([0], [0], color='gray', linestyle='dotted', label='Outer noise boundary'),
    ], loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=1, fontsize=8)
    ax.axis('off')


def show_metric_regions(mask, context):
    """Show the SNR regions and inner Sobel boundaries from an evaluation context."""
    mask = _display_mask(mask)
    colors = plt.get_cmap('tab20')
    regions = []
    boundary_overlay = np.zeros((*mask.shape, 4))
    for index, defect_id in enumerate(context.defects):
        snr = snr_regions(context, defect_id)
        regions.append({
            'id': defect_id,
            **{name: _display_array(snr[name])
               for name in ('signal', 'transient', 'noise', 'sound_outer')},
        })
        boundary = _display_array(defect_boundary(context, defect_id))
        boundary_overlay[boundary] = colors(index % colors.N)

    fig, (ax_snr, ax_boundary) = plt.subplots(
        1, 2, figsize=(12, 6), sharex=True, sharey=True
    )
    fig.canvas.header_visible = False
    draw_defect_regions(ax_snr, mask, regions)
    ax_snr.set_title('SNR regions\nSignal: solid contour | Noise: colored pixels')

    ax_boundary.imshow(mask, cmap='gray', vmin=0, vmax=255, interpolation='none')
    ax_boundary.imshow(boundary_overlay, interpolation='none')
    for index, region in enumerate(regions):
        _draw_defect_id(ax_boundary, region['id'], region['signal'], colors(index % colors.N))
    ax_boundary.set_title('Boundary Gradient Energy\nPixels used to average Sobel energy')
    ax_boundary.set_axis_off()

    fig.tight_layout()
    plt.show()
