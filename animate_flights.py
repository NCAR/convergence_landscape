#!/usr/bin/env python3
"""
Animated global map of all NCAR RAF research flights in chronological order.

Queries the aircraft database for all projects and flights, then renders an
animated GIF/MP4 where each frame adds one day's flights to a persistent map.

Usage:
    python animate_flights.py                        # Default GIF output
    python animate_flights.py --format mp4           # MP4 (requires ffmpeg)
    python animate_flights.py --fps 12 --dpi 100     # Faster, smaller output
    python animate_flights.py --downsample 30        # Coarser tracks
"""

import argparse
import os
import sys
from collections import defaultdict
from itertools import cycle

import numpy as np
from tqdm import tqdm

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
except ImportError:
    print("ERROR: psycopg2 not installed. Run: pip install psycopg2-binary")
    sys.exit(1)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# ---------------------------------------------------------------------------
# Database helpers (reused from export_all_cache.py pattern)
# ---------------------------------------------------------------------------

MISSING = -32767
MIN_TAS = 50.0


def load_db_url() -> str:
    """Load AIRCRAFT_DB_URL from environment or .env file."""
    url = os.environ.get('AIRCRAFT_DB_URL')
    if not url:
        env_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
        if os.path.exists(env_file):
            with open(env_file) as f:
                for line in f:
                    line = line.strip()
                    if line.startswith('AIRCRAFT_DB_URL='):
                        url = line.split('=', 1)[1].strip().strip('"\'')
                        break
    if not url:
        print("ERROR: AIRCRAFT_DB_URL not set. Set environment variable or create .env file.")
        sys.exit(1)
    return url


class DBConnection:
    """Reusable database connection wrapper with dict-cursor results."""

    def __init__(self, connection_string: str):
        self.connection_string = connection_string
        self._conn = None

    def _get_connection(self):
        if self._conn is None or self._conn.closed:
            self._conn = psycopg2.connect(self.connection_string)
        return self._conn

    def query(self, sql: str, params=None) -> list[dict]:
        conn = self._get_connection()
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, params)
            return [dict(row) for row in cur.fetchall()]


# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------

def fetch_all_flights(db: DBConnection) -> list[dict]:
    """Fetch all flights with project metadata, sorted chronologically."""
    return db.query("""
        SELECT f.id AS flight_id, f.flight_number, f.flight_date,
               p.project_name, p.aircraft
        FROM flights f
        JOIN projects p ON f.project_id = p.id
        WHERE f.flight_date IS NOT NULL
        ORDER BY f.flight_date, f.id
    """)


def find_nav_columns(db: DBConnection) -> tuple[str, str]:
    """Discover which lat/lon columns exist in timeseries_data."""
    rows = db.query("""
        SELECT column_name
        FROM information_schema.columns
        WHERE table_name = 'timeseries_data'
        ORDER BY column_name
    """)
    cols = {r['column_name'] for r in rows}

    lat_col = next((c for c in ['gglat', 'lat', 'latitude'] if c in cols), None)
    lon_col = next((c for c in ['gglon', 'lon', 'longitude'] if c in cols), None)
    if not lat_col or not lon_col:
        print(f"ERROR: Could not find lat/lon columns. Available: {sorted(cols)}")
        sys.exit(1)
    return lat_col, lon_col


def fetch_flight_track(
    db: DBConnection, flight_id: int, lat_col: str, lon_col: str,
    downsample: int = 10
) -> tuple[np.ndarray, np.ndarray] | None:
    """Fetch and downsample a single flight's lat/lon track."""
    rows = db.query(f"""
        SELECT {lat_col}, {lon_col}
        FROM timeseries_data
        WHERE flight_id = %s
        ORDER BY time
    """, (flight_id,))

    if not rows:
        return None

    lats = np.array([r[lat_col] if r[lat_col] is not None else np.nan for r in rows])
    lons = np.array([r[lon_col] if r[lon_col] is not None else np.nan for r in rows])

    # Filter missing data
    valid = (
        np.isfinite(lats) & np.isfinite(lons)
        & (lats != MISSING) & (lons != MISSING)
        & (np.abs(lats) > 0.01)  # filter origin-point artifacts
    )
    lats = lats[valid]
    lons = lons[valid]

    if len(lats) < 2:
        return None

    # Downsample
    lats = lats[::downsample]
    lons = lons[::downsample]

    # Insert NaN breaks at antimeridian crossings to avoid wrap-around lines
    lon_diff = np.abs(np.diff(lons))
    breaks = np.where(lon_diff > 180)[0]
    if len(breaks) > 0:
        # Insert NaN after each crossing index (work backwards to keep indices valid)
        for idx in reversed(breaks):
            lats = np.insert(lats, idx + 1, np.nan)
            lons = np.insert(lons, idx + 1, np.nan)

    return lats, lons


# ---------------------------------------------------------------------------
# Grouping
# ---------------------------------------------------------------------------

def group_flights_by_date(flights: list[dict]) -> list[list[dict]]:
    """Group flights by flight_date. If too many groups, regroup by week."""
    by_date = defaultdict(list)
    for f in flights:
        by_date[f['flight_date']].append(f)

    groups = [by_date[d] for d in sorted(by_date.keys())]

    if len(groups) > 300:
        # Regroup by ISO week
        by_week = defaultdict(list)
        for f in flights:
            d = f['flight_date']
            iso = d.isocalendar()
            by_week[(iso[0], iso[1])].append(f)
        groups = [by_week[k] for k in sorted(by_week.keys())]

    return groups


# ---------------------------------------------------------------------------
# Animation
# ---------------------------------------------------------------------------

def build_color_map(project_names: list[str]) -> dict[str, tuple]:
    """Assign a distinct, stable color to each project.

    Uses a hash of the project name so colors are consistent across runs
    and independent of which other projects are present.
    """
    import hashlib
    cmap = plt.cm.get_cmap('tab20')
    colors = {}
    for name in sorted(set(project_names)):
        # Stable index from name hash — consistent across runs
        h = int(hashlib.sha256(name.encode()).hexdigest(), 16)
        colors[name] = cmap(h % 20)
    return colors


def render_animation(
    flight_groups: list[list[dict]],
    tracks: dict[int, tuple[np.ndarray, np.ndarray]],
    color_map: dict[str, tuple],
    output_path: str,
    fmt: str = 'gif',
    fps: int = 8,
    dpi: int = 150,
):
    """Render and save the animated flight map."""
    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
    ax.set_global()
    ax.add_feature(cfeature.OCEAN, facecolor='#E6F2FF')
    ax.add_feature(cfeature.LAND, facecolor='#F5F0E1')
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor='#888888')
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, edgecolor='#BBBBBB')

    title_text = ax.set_title('', fontsize=14, fontweight='bold', pad=10)
    count_text = fig.text(
        0.5, 0.02, '', ha='center', fontsize=11, color='#444444'
    )

    # Build legend
    from matplotlib.lines import Line2D
    legend_handles = []
    for name in sorted(color_map.keys()):
        legend_handles.append(
            Line2D([0], [0], color=color_map[name], linewidth=2, label=name)
        )
    ax.legend(
        handles=legend_handles, loc='lower left', fontsize=6,
        framealpha=0.8, ncol=max(1, len(legend_handles) // 12 + 1),
        borderpad=0.5, handlelength=1.5,
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])

    cumulative_count = 0
    seen_projects = set()

    def update(frame_idx):
        nonlocal cumulative_count
        group = flight_groups[frame_idx]
        date_str = str(group[0]['flight_date'])

        for flight in group:
            fid = flight['flight_id']
            if fid not in tracks:
                continue
            lats, lons = tracks[fid]
            color = color_map.get(flight['project_name'], '#333333')
            ax.plot(
                lons, lats,
                transform=ccrs.PlateCarree(),
                color=color, linewidth=0.8, alpha=0.7,
            )
            cumulative_count += 1
            seen_projects.add(flight['project_name'])

        title_text.set_text(f'NCAR RAF Research Flights  |  {date_str}')
        count_text.set_text(
            f'{cumulative_count} flights  |  {len(seen_projects)} projects'
        )
        return []

    anim = animation.FuncAnimation(
        fig, update, frames=len(flight_groups),
        blit=False, repeat=False,
    )

    print(f"Rendering {len(flight_groups)} frames to {output_path} ...")

    if fmt == 'mp4':
        writer = animation.FFMpegWriter(fps=fps)
        anim.save(output_path, writer=writer, dpi=dpi)
    else:
        writer = animation.PillowWriter(fps=fps)
        anim.save(output_path, writer=writer, dpi=dpi)

    plt.close(fig)
    print(f"Saved: {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Animated global map of NCAR RAF research flights.'
    )
    parser.add_argument(
        '--output', default=None,
        help='Output file path (default: flights_animation.<format>)'
    )
    parser.add_argument(
        '--format', choices=['gif', 'mp4', 'both'], default='gif',
        help='Output format (default: gif)'
    )
    parser.add_argument('--fps', type=int, default=8, help='Frames per second (default: 8)')
    parser.add_argument('--dpi', type=int, default=150, help='Resolution (default: 150)')
    parser.add_argument(
        '--downsample', type=int, default=10,
        help='Take every Nth point from flight tracks (default: 10)'
    )
    args = parser.parse_args()

    # Connect
    print("Connecting to database...")
    db = DBConnection(load_db_url())

    # Discover nav columns
    lat_col, lon_col = find_nav_columns(db)
    print(f"Using navigation columns: {lat_col}, {lon_col}")

    # Fetch flight metadata
    print("Fetching flight metadata...")
    flights = fetch_all_flights(db)
    print(f"Found {len(flights)} flights across "
          f"{len(set(f['project_name'] for f in flights))} projects")

    if not flights:
        print("No flights found.")
        return

    # Fetch tracks
    print("Fetching flight tracks...")
    tracks = {}
    for flight in tqdm(flights, desc="Tracks"):
        result = fetch_flight_track(
            db, flight['flight_id'], lat_col, lon_col,
            downsample=args.downsample,
        )
        if result is not None:
            tracks[flight['flight_id']] = result

    print(f"Got {len(tracks)} valid tracks out of {len(flights)} flights")

    if not tracks:
        print("No valid tracks found.")
        return

    # Group into frames
    flight_groups = group_flights_by_date(flights)
    print(f"Grouped into {len(flight_groups)} animation frames")

    # Colors
    project_names = [f['project_name'] for f in flights]
    color_map = build_color_map(project_names)

    # Render
    formats_to_render = []
    if args.format in ('gif', 'both'):
        path = args.output if (args.output and args.format == 'gif') else 'flights_animation.gif'
        formats_to_render.append(('gif', path))
    if args.format in ('mp4', 'both'):
        path = args.output if (args.output and args.format == 'mp4') else 'flights_animation.mp4'
        formats_to_render.append(('mp4', path))

    for fmt, path in formats_to_render:
        render_animation(
            flight_groups, tracks, color_map,
            output_path=path, fmt=fmt, fps=args.fps, dpi=args.dpi,
        )


if __name__ == '__main__':
    main()
