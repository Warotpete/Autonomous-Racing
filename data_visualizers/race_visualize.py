"""
Track Visualizer
================
Loads track.npy (and optionally left_boundary.npy / right_boundary.npy / raceline.npy)
and produces a PNG showing:
    - Centerline (blue)
    - Left boundary (green)
    - Right boundary (red)
    - Raceline (purple, if available)
    - Track width shading (light grey fill between walls)

Usage:
    python visualize_track.py
    python visualize_track.py --track track.npy --output my_track.png
    python visualize_track.py --no-fill
"""

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# =============================================================================
# Default paths
# =============================================================================
DATA_DIR = os.path.expanduser('~/sim_ws_project/src/Project_A1/data')

DEFAULT_TRACK_PATH     = os.path.join(DATA_DIR, 'track.npy')
DEFAULT_LEFT_BOUNDARY  = os.path.join(DATA_DIR, 'left_boundary.npy')
DEFAULT_RIGHT_BOUNDARY = os.path.join(DATA_DIR, 'right_boundary.npy')
DEFAULT_RACELINE       = os.path.join(DATA_DIR, 'raceline.npy')
DEFAULT_OUTPUT         = os.path.join(DATA_DIR, 'raceline_visualization.png')


# =============================================================================
# Reconstruct boundaries
# =============================================================================
def reconstruct_boundaries(centerline, width_right, width_left):
    n = len(centerline)
    left_wall  = np.zeros_like(centerline)
    right_wall = np.zeros_like(centerline)

    for i in range(n):
        prev_idx = (i - 1) % n
        next_idx = (i + 1) % n

        tangent = centerline[next_idx] - centerline[prev_idx]
        norm = np.linalg.norm(tangent)

        if norm < 1e-9:
            tangent_dir = np.array([1.0, 0.0])
        else:
            tangent_dir = tangent / norm

        normal_left = np.array([-tangent_dir[1], tangent_dir[0]])

        c = centerline[i]
        left_wall[i]  = c + width_left[i]  * normal_left
        right_wall[i] = c - width_right[i] * normal_left

    return left_wall, right_wall


# =============================================================================
# Plotting
# =============================================================================
def plot_track(centerline, left_boundary, right_boundary,
               output_path, show_fill=True, title='Track map',
               raceline=None):

    fig, ax = plt.subplots(figsize=(12, 10))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('#f8f8f8')

    # --- Track fill ---
    if show_fill:
        left_closed  = np.vstack([left_boundary,  left_boundary[0]])
        right_closed = np.vstack([right_boundary, right_boundary[0]])

        track_x = np.concatenate([left_closed[:, 0], right_closed[::-1, 0]])
        track_y = np.concatenate([left_closed[:, 1], right_closed[::-1, 1]])

        ax.fill(track_x, track_y,
                color='#e0e0e0', alpha=0.5, label='Track surface')

    # --- Boundaries ---
    left_plot = np.vstack([left_boundary, left_boundary[0]])
    right_plot = np.vstack([right_boundary, right_boundary[0]])

    ax.plot(left_plot[:, 0], left_plot[:, 1],
            color='#2ca02c', linewidth=1.5, label='Left wall', zorder=2)

    ax.plot(right_plot[:, 0], right_plot[:, 1],
            color='#d62728', linewidth=1.5, label='Right wall', zorder=2)

    # --- Centerline ---
    center_plot = np.vstack([centerline, centerline[0]])
    ax.plot(center_plot[:, 0], center_plot[:, 1],
            color='#1f77b4', linestyle='--', linewidth=1.2,
            label='Centerline', zorder=3)

    # --- Raceline (NEW) ---
    if raceline is not None:
        raceline_plot = np.vstack([raceline, raceline[0]])

        # optional glow effect
        ax.plot(raceline_plot[:, 0], raceline_plot[:, 1],
                color='#d8a0ff', linewidth=4, alpha=0.3, zorder=3)

        ax.plot(raceline_plot[:, 0], raceline_plot[:, 1],
                color='#800080', linewidth=2.0,
                label='Raceline', zorder=4)

    # --- Start marker ---
    ax.plot(centerline[0, 0], centerline[0, 1],
            'o', color='#ff7f0e', markersize=10,
            markeredgecolor='black', label='Start', zorder=5)

    # --- Direction arrow ---
    arrow_idx = max(1, len(centerline) // 20)
    ax.annotate('',
                xy=centerline[arrow_idx],
                xytext=centerline[0],
                arrowprops=dict(arrowstyle='->', color='#ff7f0e', lw=2.0),
                zorder=5)

    # --- Formatting ---
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    # --- Stats ---
    n_pts = len(centerline)
    diffs = np.diff(center_plot, axis=0)
    track_length = np.sum(np.linalg.norm(diffs, axis=1))

    avg_width_left  = np.mean(np.linalg.norm(left_boundary - centerline, axis=1))
    avg_width_right = np.mean(np.linalg.norm(right_boundary - centerline, axis=1))

    stats = (
        f'Points: {n_pts}\n'
        f'Length: {track_length:.1f} m\n'
        f'Width: {(avg_width_left + avg_width_right):.2f} m'
    )

    ax.text(0.02, 0.98, stats,
            transform=ax.transAxes, fontsize=9,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

    print(f'Saved: {output_path}')


# =============================================================================
# Main
# =============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--track', default=DEFAULT_TRACK_PATH)
    parser.add_argument('--left', default=DEFAULT_LEFT_BOUNDARY)
    parser.add_argument('--right', default=DEFAULT_RIGHT_BOUNDARY)
    parser.add_argument('--raceline', default=DEFAULT_RACELINE)
    parser.add_argument('--output', default=DEFAULT_OUTPUT)
    parser.add_argument('--no-fill', action='store_true')
    parser.add_argument('--title', default='Track map')

    args = parser.parse_args()

    if not os.path.exists(args.track):
        print(f'ERROR: Missing {args.track}')
        return

    track = np.load(args.track)
    centerline  = track[:, :2]
    width_right = track[:, 2]
    width_left  = track[:, 3]

    # --- Boundaries ---
    if os.path.exists(args.left) and os.path.exists(args.right):
        left_boundary  = np.load(args.left)
        right_boundary = np.load(args.right)
    else:
        left_boundary, right_boundary = reconstruct_boundaries(
            centerline, width_right, width_left
        )

    # --- Raceline ---
    raceline = None
    if os.path.exists(args.raceline):
        rl = np.load(args.raceline)
        if rl.ndim >= 2 and rl.shape[1] >= 2:
            raceline = rl[:, :2]
            print(f'Loaded raceline: {rl.shape}')
        else:
            print('Invalid raceline.npy format — skipping')

    # --- Plot ---
    plot_track(
        centerline=centerline,
        left_boundary=left_boundary,
        right_boundary=right_boundary,
        output_path=args.output,
        show_fill=not args.no_fill,
        title=args.title,
        raceline=raceline
    )


if __name__ == '__main__':
    main()