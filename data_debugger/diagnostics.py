"""
Track Diagnostic Tool
=====================
Analyses track.npy to identify what's going wrong with the mapping.

Produces multiple diagnostic plots:
    1. Raw points (no lines) — see if the points themselves form a track
    2. Sequential order — colour points by index to see collection order
    3. Width histogram — detect outlier width values
    4. Jump distances — detect large gaps in the point sequence
    5. Cleaned track — after filtering outliers

Usage:
    python3 diagnose_track.py
    python3 diagnose_track.py --track /path/to/track.npy
"""

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


DATA_DIR = os.path.expanduser('~/sim_ws_project/src/Project_A1/data')
DEFAULT_TRACK = os.path.join(DATA_DIR, 'track.npy')


def diagnose(track_path, output_dir):
    track = np.load(track_path)
    print(f'Loaded: {track.shape}')
    
    cx, cy = track[:, 0], track[:, 1]
    wr, wl = track[:, 2], track[:, 3]
    n = len(track)

    os.makedirs(output_dir, exist_ok=True)

    # ================================================================
    # Plot 1: Raw scatter — just the points, no lines
    # ================================================================
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.scatter(cx, cy, s=1, c='blue', alpha=0.3)
    ax.set_aspect('equal')
    ax.set_title(f'Raw centerline points (n={n}) — no connecting lines')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(output_dir, '1_raw_scatter.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('Saved: 1_raw_scatter.png')

    # ================================================================
    # Plot 2: Coloured by collection order (index)
    # ================================================================
    fig, ax = plt.subplots(figsize=(10, 10))
    sc = ax.scatter(cx, cy, s=2, c=np.arange(n), cmap='viridis', alpha=0.5)
    plt.colorbar(sc, ax=ax, label='Point index (collection order)')
    ax.set_aspect('equal')
    ax.set_title('Points coloured by collection order')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.grid(True, alpha=0.3)
    # Mark start and end
    ax.plot(cx[0], cy[0], 'o', color='red', markersize=10, label='First point')
    ax.plot(cx[-1], cy[-1], 's', color='orange', markersize=10, label='Last point')
    ax.legend()
    fig.savefig(os.path.join(output_dir, '2_collection_order.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('Saved: 2_collection_order.png')

    # ================================================================
    # Plot 3: Sequential jump distances
    # ================================================================
    dx = np.diff(cx)
    dy = np.diff(cy)
    jumps = np.sqrt(dx**2 + dy**2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(jumps, linewidth=0.5)
    ax1.set_title('Distance between consecutive points')
    ax1.set_xlabel('Point index')
    ax1.set_ylabel('Jump distance (m)')
    ax1.axhline(y=np.median(jumps), color='green', linestyle='--', 
                label=f'Median: {np.median(jumps):.4f} m')
    ax1.axhline(y=0.5, color='red', linestyle='--', label='0.5m threshold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.hist(jumps, bins=100, edgecolor='none')
    ax2.set_title('Jump distance histogram')
    ax2.set_xlabel('Distance (m)')
    ax2.set_ylabel('Count')
    ax2.axvline(x=0.5, color='red', linestyle='--', label='0.5m threshold')
    ax2.set_yscale('log')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, '3_jump_distances.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('Saved: 3_jump_distances.png')

    n_big_jumps = np.sum(jumps > 0.5)
    print(f'  Jump stats: median={np.median(jumps):.4f}m, '
          f'max={jumps.max():.2f}m, jumps>0.5m: {n_big_jumps}')

    # ================================================================
    # Plot 4: Width analysis
    # ================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(wl, linewidth=0.5, label='Left width', color='green')
    ax1.plot(wr, linewidth=0.5, label='Right width', color='red')
    ax1.set_title('Track widths along the path')
    ax1.set_xlabel('Point index')
    ax1.set_ylabel('Width (m)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.hist(wl, bins=50, alpha=0.5, label='Left', color='green')
    ax2.hist(wr, bins=50, alpha=0.5, label='Right', color='red')
    ax2.set_title('Width histogram')
    ax2.set_xlabel('Width (m)')
    ax2.set_ylabel('Count')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, '4_widths.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('Saved: 4_widths.png')

    print(f'  Width stats: left [{wl.min():.2f}, {wl.max():.2f}]m, '
          f'right [{wr.min():.2f}, {wr.max():.2f}]m')

    # ================================================================
    # Plot 5: Cleaned track — remove outlier points
    # ================================================================
    # Strategy: remove points where the jump to the next point is too large
    # AND where widths are unreasonable
    
    MAX_JUMP = 0.3           # metres — max distance between consecutive points
    MAX_WIDTH = 3.0          # metres — reject implausibly wide readings
    MIN_WIDTH = 0.1          # metres — reject implausibly narrow readings

    # Build a mask of good points
    good = np.ones(n, dtype=bool)
    
    # Filter by width
    good &= (wl > MIN_WIDTH) & (wl < MAX_WIDTH)
    good &= (wr > MIN_WIDTH) & (wr < MAX_WIDTH)
    
    track_clean = track[good]
    cx_c, cy_c = track_clean[:, 0], track_clean[:, 1]
    
    print(f'  After width filter: {len(track_clean)}/{n} points kept')
    
    # Now remove large jumps from the cleaned set
    if len(track_clean) > 10:
        jumps_c = np.sqrt(np.diff(cx_c)**2 + np.diff(cy_c)**2)
        good2 = np.ones(len(track_clean), dtype=bool)
        for i in range(len(jumps_c)):
            if jumps_c[i] > MAX_JUMP:
                good2[i + 1] = False
        track_clean2 = track_clean[good2]
        print(f'  After jump filter:  {len(track_clean2)}/{len(track_clean)} points kept')
    else:
        track_clean2 = track_clean

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

    # Before
    ax1.scatter(cx, cy, s=1, c='blue', alpha=0.3)
    ax1.set_aspect('equal')
    ax1.set_title(f'Before cleaning ({n} pts)')
    ax1.grid(True, alpha=0.3)

    # After
    if len(track_clean2) > 0:
        cx2, cy2 = track_clean2[:, 0], track_clean2[:, 1]
        ax2.scatter(cx2, cy2, s=2, c=np.arange(len(track_clean2)), 
                    cmap='viridis', alpha=0.5)
        ax2.set_aspect('equal')
        ax2.set_title(f'After cleaning ({len(track_clean2)} pts)')
        
        # Save cleaned track
        clean_path = os.path.join(output_dir, 'track_cleaned.npy')
        np.save(clean_path, track_clean2)
        print(f'  Saved cleaned track: {clean_path}')
    else:
        ax2.set_title('No points survived cleaning!')
    
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, '5_cleaned.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('Saved: 5_cleaned.png')

    # ================================================================
    # Summary
    # ================================================================
    print('\n' + '='*60)
    print('DIAGNOSIS SUMMARY')
    print('='*60)
    
    # Check for drift signature: points spread over large area
    x_spread = cx.max() - cx.min()
    y_spread = cy.max() - cy.min()
    print(f'Spatial spread: {x_spread:.1f} x {y_spread:.1f} m')
    
    # Check if points cluster (spiral/overlap)
    from scipy.spatial import KDTree
    tree = KDTree(track[:, :2])
    # For each point, count neighbours within 0.1m
    counts = tree.query_ball_point(track[:, :2], r=0.1)
    avg_density = np.mean([len(c) for c in counts])
    print(f'Avg point density (neighbours within 0.1m): {avg_density:.1f}')
    
    if avg_density > 20:
        print('\n>>> HIGH DENSITY detected — points are piling up.')
        print('    This means the car is revisiting the same area')
        print('    but the pose estimate thinks it is somewhere different.')
        print('    LIKELY CAUSE: ICP is overcorrecting the simulator odom.')
        print('    FIX: Use the original mapping.py with simulator odom,')
        print('         or disable ICP refinement (set ICP to identity).')
    
    median_jump = np.median(jumps)
    if median_jump > 0.1:
        print(f'\n>>> LARGE MEDIAN JUMP ({median_jump:.3f}m) — points are not dense.')
        print('    This could mean the car was moving too fast or')
        print('    the MIN_CENTERLINE_POINT_SPACING is too large.')
    
    if n_big_jumps > n * 0.1:
        print(f'\n>>> {n_big_jumps} BIG JUMPS (>0.5m) — {n_big_jumps/n*100:.0f}% of points.')
        print('    The sequential order has many discontinuities.')
        print('    Points were mapped at scattered locations.')


def main():
    parser = argparse.ArgumentParser(description='Diagnose track.npy')
    parser.add_argument('--track', default=DEFAULT_TRACK)
    parser.add_argument('--output', default=os.path.join(DATA_DIR, 'diagnostics'))
    args = parser.parse_args()

    if not os.path.exists(args.track):
        print(f'ERROR: {args.track} not found')
        return

    diagnose(args.track, args.output)


if __name__ == '__main__':
    main()