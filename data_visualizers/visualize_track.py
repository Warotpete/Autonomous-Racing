"""
Track Visualizer
================
Loads track.npy (and optionally left_boundary.npy / right_boundary.npy)
and produces a PNG showing:
    - Centerline (blue)
    - Left boundary (green)
    - Right boundary (red)
    - Track width shading (light grey fill between walls)

Usage:
    python visualize_track.py                         # uses default paths
    python visualize_track.py --track /path/to/track.npy
    python visualize_track.py --track track.npy --output my_track.png
    python visualize_track.py --no-fill               # skip the shaded fill

Input:
    track.npy — shape (N, 4): [x_center, y_center, width_right, width_left]

    Optionally also reads:
        left_boundary.npy  — shape (N, 2): [x, y]
        right_boundary.npy — shape (N, 2): [x, y]

    If boundary files exist, they are plotted directly.
    If not, boundaries are reconstructed from the centerline + widths
    using local normals (same method as optimizer.py).

Output:
    track_visualization.png (or custom name via --output)
"""

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')           # non-interactive backend (no GUI needed)
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch


# =============================================================================
# Default paths (match your project structure)
# =============================================================================
DATA_DIR = os.path.expanduser('~/sim_ws_project/src/Project_A1/data')
DEFAULT_TRACK_PATH     = os.path.join(DATA_DIR, 'track.npy')
DEFAULT_LEFT_BOUNDARY  = os.path.join(DATA_DIR, 'left_boundary.npy')
DEFAULT_RIGHT_BOUNDARY = os.path.join(DATA_DIR, 'right_boundary.npy')
DEFAULT_OUTPUT         = os.path.join(DATA_DIR, 'track_visualization.png')


# =============================================================================
# Reconstruct boundaries from centerline + widths
# =============================================================================

def reconstruct_boundaries(centerline, width_right, width_left):
    """
    Given the centerline and per-point track widths, reconstruct
    the left and right boundary points using local normals.

    For each centerline point i:
        tangent  = centerline[i+1] - centerline[i-1]   (central difference)
        normal   = rotate tangent 90° left = [-ty, tx]
        left[i]  = center[i] + width_left[i]  * normal
        right[i] = center[i] - width_right[i] * normal

    This is the same method used in optimizer.py's reconstruct_boundaries().
    """
    n = len(centerline)
    left_wall  = np.zeros_like(centerline)
    right_wall = np.zeros_like(centerline)

    for i in range(n):
        prev_idx = (i - 1) % n
        next_idx = (i + 1) % n

        tangent = centerline[next_idx] - centerline[prev_idx]
        tangent_norm = np.linalg.norm(tangent)

        if tangent_norm < 1e-9:
            tangent_dir = np.array([1.0, 0.0])
        else:
            tangent_dir = tangent / tangent_norm

        # Normal pointing left: rotate tangent 90° CCW
        normal_left = np.array([-tangent_dir[1], tangent_dir[0]])

        c = centerline[i]
        left_wall[i]  = c + width_left[i]  * normal_left
        right_wall[i] = c - width_right[i] * normal_left

    return left_wall, right_wall


# =============================================================================
# Plotting
# =============================================================================

def plot_track(centerline, left_boundary, right_boundary,
               output_path, show_fill=True, title='Track map'):
    """
    Generate a publication-quality PNG of the track.

    Layers (bottom to top):
        1. Shaded fill between left and right boundaries (track surface)
        2. Left boundary (green)
        3. Right boundary (red)
        4. Centerline (blue, dashed)
        5. Start point marker
        6. Direction arrow
    """
    fig, ax = plt.subplots(figsize=(12, 10))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('#f8f8f8')

    # --- Layer 1: Track surface fill ---
    if show_fill:
        # Close the loop by appending the first point
        left_closed  = np.vstack([left_boundary,  left_boundary[0]])
        right_closed = np.vstack([right_boundary, right_boundary[0]])

        # Fill between left and right boundaries
        # We create a closed polygon: left wall forward + right wall backward
        track_polygon_x = np.concatenate([left_closed[:, 0], right_closed[::-1, 0]])
        track_polygon_y = np.concatenate([left_closed[:, 1], right_closed[::-1, 1]])

        ax.fill(track_polygon_x, track_polygon_y,
                color='#e0e0e0', alpha=0.5, label='Track surface')

    # --- Layer 2: Left boundary (green) ---
    left_plot = np.vstack([left_boundary, left_boundary[0]])   # close the loop
    ax.plot(left_plot[:, 0], left_plot[:, 1],
            color='#2ca02c', linewidth=1.5, label='Left wall', zorder=2)

    # --- Layer 3: Right boundary (red) ---
    right_plot = np.vstack([right_boundary, right_boundary[0]])
    ax.plot(right_plot[:, 0], right_plot[:, 1],
            color='#d62728', linewidth=1.5, label='Right wall', zorder=2)

    # --- Layer 4: Centerline (blue dashed) ---
    center_plot = np.vstack([centerline, centerline[0]])
    ax.plot(center_plot[:, 0], center_plot[:, 1],
            color='#1f77b4', linewidth=1.2, linestyle='--',
            label='Centerline', zorder=3)

    # --- Layer 5: Start point ---
    ax.plot(centerline[0, 0], centerline[0, 1],
            'o', color='#ff7f0e', markersize=10, markeredgecolor='black',
            markeredgewidth=1.0, label='Start', zorder=5)

    # --- Layer 6: Direction arrow (shows which way the track goes) ---
    #   Pick a point ~5% along the track for the arrow
    arrow_idx = max(1, len(centerline) // 20)
    dx = centerline[arrow_idx, 0] - centerline[0, 0]
    dy = centerline[arrow_idx, 1] - centerline[0, 1]
    ax.annotate('',
                xy=(centerline[arrow_idx, 0], centerline[arrow_idx, 1]),
                xytext=(centerline[0, 0], centerline[0, 1]),
                arrowprops=dict(arrowstyle='->', color='#ff7f0e', lw=2.0),
                zorder=5)

    # --- Formatting ---
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=16, fontweight='bold', pad=15)
    ax.set_xlabel('X (metres)', fontsize=12)
    ax.set_ylabel('Y (metres)', fontsize=12)
    ax.legend(loc='best', fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3, linewidth=0.5)

    # Add stats text box
    n_pts = len(centerline)
    # Compute approximate track length
    diffs = np.diff(center_plot, axis=0)
    track_length = np.sum(np.linalg.norm(diffs, axis=1))
    # Compute average track width
    avg_width_left  = np.mean(np.linalg.norm(left_boundary - centerline, axis=1))
    avg_width_right = np.mean(np.linalg.norm(right_boundary - centerline, axis=1))
    avg_total_width = avg_width_left + avg_width_right

    stats_text = (
        f'Points: {n_pts}\n'
        f'Track length: {track_length:.1f} m\n'
        f'Avg width: {avg_total_width:.2f} m\n'
        f'  Left: {avg_width_left:.2f} m\n'
        f'  Right: {avg_width_right:.2f} m'
    )
    ax.text(0.02, 0.98, stats_text,
            transform=ax.transAxes, fontsize=9,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                      edgecolor='gray', alpha=0.8))

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)

    print(f'Saved: {output_path}')
    print(f'  {n_pts} centerline points')
    print(f'  Track length: {track_length:.1f} m')
    print(f'  Average total width: {avg_total_width:.2f} m')


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Visualize track.npy as PNG')
    parser.add_argument('--track',  default=DEFAULT_TRACK_PATH,
                        help='Path to track.npy')
    parser.add_argument('--left',   default=DEFAULT_LEFT_BOUNDARY,
                        help='Path to left_boundary.npy (optional)')
    parser.add_argument('--right',  default=DEFAULT_RIGHT_BOUNDARY,
                        help='Path to right_boundary.npy (optional)')
    parser.add_argument('--output', default=DEFAULT_OUTPUT,
                        help='Output PNG path')
    parser.add_argument('--no-fill', action='store_true',
                        help='Skip the shaded track surface')
    parser.add_argument('--title',  default='Track map',
                        help='Plot title')
    args = parser.parse_args()

    # --- Load track data ---
    if not os.path.exists(args.track):
        print(f'ERROR: Track file not found: {args.track}')
        print(f'Run the mapping node first to generate track.npy')
        return

    track = np.load(args.track)
    print(f'Loaded track: shape {track.shape}')

    if track.ndim != 2 or track.shape[1] < 4:
        print(f'ERROR: Expected (N, 4) array with columns '
              f'[x_center, y_center, width_right, width_left]')
        return

    centerline  = track[:, :2]
    width_right = track[:, 2]
    width_left  = track[:, 3]

    # --- Load or reconstruct boundaries ---
    if os.path.exists(args.left) and os.path.exists(args.right):
        left_boundary  = np.load(args.left)
        right_boundary = np.load(args.right)
        print(f'Loaded boundary files: left={left_boundary.shape}, '
              f'right={right_boundary.shape}')

        # Boundary files may have different length than centerline
        # (if some scans were skipped). Use the shorter length.
        min_len = min(len(centerline), len(left_boundary), len(right_boundary))
        centerline     = centerline[:min_len]
        left_boundary  = left_boundary[:min_len]
        right_boundary = right_boundary[:min_len]
        width_right    = width_right[:min_len]
        width_left     = width_left[:min_len]
    else:
        print('Boundary files not found — reconstructing from centerline + widths')
        left_boundary, right_boundary = reconstruct_boundaries(
            centerline, width_right, width_left
        )

    # --- Plot ---
    plot_track(
        centerline=centerline,
        left_boundary=left_boundary,
        right_boundary=right_boundary,
        output_path=args.output,
        show_fill=not args.no_fill,
        title=args.title
    )


if __name__ == '__main__':
    main()
