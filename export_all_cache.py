#!/usr/bin/env python3
"""
Export all projects from the aircraft database into a unified cache for MAE training.

Builds a canonical variable mapping by stripping instrument suffixes and merging
variables with matching units. Exports per-project NPZ files with a shared vocabulary.

Usage:
    python export_all_cache.py                          # Export all projects
    python export_all_cache.py --dry-run                # Only build canonical mapping
    python export_all_cache.py --projects CGWAVES GOTHAAM  # Export specific projects
    python export_all_cache.py --force                  # Recompute cached files
    python export_all_cache.py --cache-dir ./my_cache   # Custom output directory
"""

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone

import numpy as np
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_CACHE_DIR = './cache_all'
WINDOW_SIZE = 30       # seconds
STRIDE = 5             # seconds
MIN_TAS = 50.0         # m/s, exclude ground data
MAX_WINDOWS_PER_FLIGHT = 500
MIN_AVAIL_FRACTION = 0.3
NORM_SAMPLE_PER_FLIGHT = 1000
PERCENTILE_CLIP = (1, 99)

# Categories to EXCLUDE from model input
EXCLUDED_CATEGORIES = {
    'housekeeping',
    'raw',
    "uncorr'd_raw",
    'uncorrected_raw',
}

# Categories that form the "backbone" (never fully masked in model)
BACKBONE_CATEGORIES = {'atmospheric_state', 'atmos._state', 'thermodynamic'}

# ---------------------------------------------------------------------------
# Light variable mode: ~21 curated variables for reduced memory footprint
# ---------------------------------------------------------------------------
# Exact canonical name -> light output name
LIGHT_VARS_EXACT = {
    'ATX': 'ATX',
    'THETA': 'THETA',
    'THETAV': 'THETAV',
    'PSXC': 'PSXC',
    'DPXC': 'DPXC',
    'MR': 'MR',
    'RHUM': 'RHUM',
    'GGALT': 'GGALT',
    'GGLAT': 'GGLAT',
    'GGLON': 'GGLON',
    'TASX': 'TASX',
    'PLWCC': 'PLWCC',
}

# (canonical prefix, light output name) -- matched against start of canonical name
# Order matters: longer prefixes first to avoid false matches
LIGHT_VARS_PREFIX = [
    ('WIC', 'WI'), ('WIX', 'WI'),       # vertical wind
    ('UIC', 'UI'), ('UXC', 'UI'),        # east wind
    ('VIC', 'VI'), ('VYC', 'VI'),        # north wind
    ('WSC', 'WS'),                        # wind speed
    ('WDC', 'WD'),                        # wind direction
    ('CO', 'CO'),                         # CO (from CO_PIC, CO_ARI after suffix strip)
    ('FO3', 'O3'),                        # ozone (from FO3C_ACD, FO3_ACD after suffix strip)
    ('CONCU', 'CONCU'),                   # aerosol concentration
]

# Light name -> group assignment
LIGHT_GROUP_MAP = {
    'ATX': 'atmospheric_state', 'THETA': 'atmospheric_state',
    'THETAV': 'atmospheric_state', 'PSXC': 'atmospheric_state',
    'DPXC': 'atmospheric_state', 'MR': 'atmospheric_state',
    'RHUM': 'atmospheric_state',
    'GGALT': 'navigation', 'GGLAT': 'navigation', 'GGLON': 'navigation',
    'TASX': 'navigation',
    'WI': 'wind', 'UI': 'wind', 'VI': 'wind', 'WS': 'wind', 'WD': 'wind',
    'PLWCC': 'cloud_and_precip',
    'CO': 'chemistry', 'O3': 'chemistry', 'CONCU': 'aerosol',
}

# Known instrument suffixes, ordered longest-first for greedy matching.
# These are stripped to produce base variable names.
KNOWN_SUFFIXES = [
    # Multi-component / long suffixes first
    '_wviso2346', '_wviso2', '_wviso1',
    '_gpdacq', '_tdacq1', '_tdacq2', '_tdacq',
    '_aent1', '_aent2', '_mpdb0',
    # Chemistry instruments
    '_acom', '_aero', '_toga',
    '_ams', '_ari', '_pic', '_qcl',
    # Ozone instruments
    '_acd', '_raf',
    # Hygrometers
    '_dpb', '_dpl', '_dpr', '_dpt', '_vxl',
    # Particle / aerosol
    '_ccn1', '_ccn2', '_cfdc', '_cviu', '_fbtm',
    '_harp', '_ipm2', '_isaf', '_phips',
    '_sdi', '_sp2', '_spt', '_wyo', '_nev', '_cvi',
    # Cloud probes
    '_lpc', '_lpi', '_lpo',
    '_lwi', '_lwii', '_lwo', '_lwoi', '_lwoo',
    '_rpc', '_rpi', '_rpo',
    '_ro', '_rwo', '_rwii', '_rwio', '_rwoi', '_rwoo',
    # INS / GPS variants
    '_irs2', '_irs3', '_gps1',
    '_a2', '_a',
    '_udp', '_gp',
    # Terrain
    '_srtm',
]

# Suffixes that are NOT instrument identifiers -- do not strip
NON_INSTRUMENT_SUFFIXES = {'_FLAG', '_ID', '_SCALE', '_OFFSET'}


# ---------------------------------------------------------------------------
# Group normalization: map DB categories to stable group names
# ---------------------------------------------------------------------------

GROUP_MAP = {
    'atmospheric_state': 'atmospheric_state',
    'atmos._state': 'atmospheric_state',
    'atmospheric state': 'atmospheric_state',
    'thermodynamic': 'atmospheric_state',
    'aircraft_state': 'navigation',
    'aircraft state': 'navigation',
    'position': 'navigation',
    'navigation': 'navigation',
    'wind': 'wind',
    'chemistry': 'chemistry',
    'composition': 'chemistry',
    'aerosol': 'aerosol',
    'cloudandprecip': 'cloud_and_precip',
    'cloud_and_precip': 'cloud_and_precip',
    'cloud and precip': 'cloud_and_precip',
    'liquid_water': 'cloud_and_precip',
    'radiation': 'radiation',
    'derived': 'derived',
    'analog': 'other',
    'housekeeping': 'housekeeping',
    'raw': 'raw',
    "uncorr'd_raw": 'raw',
    'uncorrected_raw': 'raw',
    'unknown': 'other',
}


def normalize_group(category: str | None) -> str:
    """Map a database category string to a stable group name."""
    if not category:
        return 'other'
    return GROUP_MAP.get(category.lower().strip(), 'other')


# ---------------------------------------------------------------------------
# Database connection
# ---------------------------------------------------------------------------

try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
except ImportError:
    print("ERROR: psycopg2 not installed. Run: pip install psycopg2-binary")
    sys.exit(1)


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
# Project discovery
# ---------------------------------------------------------------------------

def discover_all_projects(db_conn: DBConnection) -> list[dict]:
    """Discover all projects that have at least one flight."""
    return db_conn.query("""
        SELECT p.id, p.project_name, p.aircraft, p.year, p.status,
               COUNT(f.id) as n_flights
        FROM projects p
        JOIN flights f ON p.id = f.project_id
        GROUP BY p.id
        HAVING COUNT(f.id) > 0
        ORDER BY p.project_name
    """)


# ---------------------------------------------------------------------------
# Variable harmonization
# ---------------------------------------------------------------------------

@dataclass
class VariantInfo:
    """One instrument variant of a variable."""
    original_name: str
    suffix: str | None
    units: str | None
    long_name: str | None
    category: str | None
    project_ids: list[int] = field(default_factory=list)


@dataclass
class CanonicalVariable:
    """A canonical variable that may have multiple instrument variants."""
    canonical_name: str
    units: str | None
    category: str | None
    group: str
    variants: list[VariantInfo] = field(default_factory=list)
    is_merged: bool = False


def load_all_variable_metadata(db_conn: DBConnection) -> dict[str, dict]:
    """
    Load variable metadata joined with project availability.
    Returns dict keyed by variable_name (uppercase).
    """
    rows = db_conn.query("""
        SELECT vm.variable_name, vm.clean_name, vm.long_name,
               vm.units, vm.category,
               array_agg(DISTINCT vp.project_id) as project_ids
        FROM variable_metadata vm
        JOIN variable_projects vp ON vm.id = vp.variable_id
        GROUP BY vm.id
        ORDER BY vm.variable_name
    """)
    return {r['variable_name'].upper(): r for r in rows}


def strip_instrument_suffix(variable_name: str) -> tuple[str, str | None]:
    """
    Strip a known instrument suffix from a variable name.
    Returns (base_name, suffix_without_underscore) or (original_name, None).
    """
    name_upper = variable_name.upper()
    for suffix in KNOWN_SUFFIXES:
        suffix_upper = suffix.upper()
        if name_upper.endswith(suffix_upper):
            base = name_upper[:-len(suffix_upper)]
            if len(base) >= 2 and suffix_upper not in NON_INSTRUMENT_SUFFIXES:
                return base, suffix_upper.lstrip('_')
    return name_upper, None


def _pick_best_category(variants: list[VariantInfo]) -> str | None:
    """Pick the most informative category from a list of variants."""
    cats = [v.category for v in variants if v.category]
    if not cats:
        return None
    preferred = [c for c in cats if c.lower() not in ('raw', 'unknown', 'housekeeping')]
    if preferred:
        return Counter(preferred).most_common(1)[0][0]
    return Counter(cats).most_common(1)[0][0]


def build_equivalence_groups(
    all_metadata: dict[str, dict],
) -> dict[str, CanonicalVariable]:
    """
    Build the canonical variable mapping.

    Algorithm:
    1. Strip instrument suffix to get base_name
    2. Group variables by base_name
    3. If all variants in a group share units -> merge to one canonical variable
    4. If units differ -> keep each variant as a separate canonical variable
    """
    # Group by base name
    base_groups: dict[str, list[VariantInfo]] = defaultdict(list)

    for var_name, meta in all_metadata.items():
        base_name, suffix = strip_instrument_suffix(var_name)
        variant = VariantInfo(
            original_name=var_name,
            suffix=suffix,
            units=meta.get('units'),
            long_name=meta.get('long_name'),
            category=meta.get('category'),
            project_ids=meta.get('project_ids', []),
        )
        base_groups[base_name].append(variant)

    canonical_map: dict[str, CanonicalVariable] = {}

    for base_name, variants in sorted(base_groups.items()):
        if len(variants) == 1:
            v = variants[0]
            canonical_map[base_name] = CanonicalVariable(
                canonical_name=base_name,
                units=v.units,
                category=v.category,
                group=normalize_group(v.category),
                variants=variants,
                is_merged=False,
            )
        else:
            # Multiple variants -- check units
            units_set = {v.units for v in variants if v.units}
            if len(units_set) <= 1:
                # Units match (or all None) -> MERGE
                canonical_map[base_name] = CanonicalVariable(
                    canonical_name=base_name,
                    units=units_set.pop() if units_set else None,
                    category=_pick_best_category(variants),
                    group=normalize_group(_pick_best_category(variants)),
                    variants=variants,
                    is_merged=True,
                )
            else:
                # Units DIFFER -> keep separate
                for v in variants:
                    canonical_map[v.original_name] = CanonicalVariable(
                        canonical_name=v.original_name,
                        units=v.units,
                        category=v.category,
                        group=normalize_group(v.category),
                        variants=[v],
                        is_merged=False,
                    )

    return canonical_map


# ---------------------------------------------------------------------------
# Unified vocabulary
# ---------------------------------------------------------------------------

class UnifiedVocabulary:
    """Unified vocabulary across all projects using canonical variable names."""

    def __init__(self):
        self.var_to_idx: dict[str, int] = {}
        self.idx_to_var: dict[int, str] = {}
        self.group_map: dict[str, str] = {}
        self._next_idx = 0

        self.PAD_IDX = self._register('<PAD>', group='special')
        self.UNK_IDX = self._register('<UNK>', group='special')

    def _register(self, name: str, group: str = 'other') -> int:
        if name not in self.var_to_idx:
            idx = self._next_idx
            self.var_to_idx[name] = idx
            self.idx_to_var[idx] = name
            self.group_map[name] = group
            self._next_idx += 1
        return self.var_to_idx[name]

    def register_canonical_variables(
        self,
        canonical_map: dict[str, CanonicalVariable],
        excluded_groups: set[str],
    ) -> None:
        """Register all canonical variables, excluding unwanted groups."""
        for canon_name in sorted(canonical_map.keys()):
            canon_var = canonical_map[canon_name]
            if canon_var.group not in excluded_groups:
                self._register(canon_name, group=canon_var.group)

    def __len__(self) -> int:
        return len(self.var_to_idx)

    def __getitem__(self, name: str) -> int:
        return self.var_to_idx.get(name, self.UNK_IDX)

    def save(self, path: str) -> None:
        with open(path, 'w') as f:
            json.dump({
                'var_to_idx': self.var_to_idx,
                'idx_to_var': {str(k): v for k, v in self.idx_to_var.items()},
                'group_map': self.group_map,
            }, f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'UnifiedVocabulary':
        vocab = cls.__new__(cls)
        with open(path) as f:
            data = json.load(f)
        vocab.var_to_idx = data['var_to_idx']
        vocab.idx_to_var = {int(k): v for k, v in data['idx_to_var'].items()}
        vocab.group_map = data['group_map']
        vocab._next_idx = max(vocab.idx_to_var.keys()) + 1 if vocab.idx_to_var else 0
        vocab.PAD_IDX = vocab.var_to_idx.get('<PAD>', 0)
        vocab.UNK_IDX = vocab.var_to_idx.get('<UNK>', 1)
        return vocab


# ---------------------------------------------------------------------------
# Per-project variable resolution
# ---------------------------------------------------------------------------

@dataclass
class ProjectVariableResolution:
    """Maps a canonical variable to the actual DB column for one project."""
    canonical_name: str
    source_columns: list[str]
    preferred_column: str


def get_project_variable_set(db_conn: DBConnection, project_id: int) -> set[str]:
    """Get the set of variable names available in a project (uppercase)."""
    rows = db_conn.query("""
        SELECT vm.variable_name
        FROM variable_metadata vm
        JOIN variable_projects vp ON vm.id = vp.variable_id
        WHERE vp.project_id = %s
    """, (project_id,))
    return {r['variable_name'].upper() for r in rows}


def get_timeseries_columns(db_conn: DBConnection) -> set[str]:
    """Get the set of column names in timeseries_data (lowercase)."""
    rows = db_conn.query("""
        SELECT column_name
        FROM information_schema.columns
        WHERE table_name = 'timeseries_data'
    """)
    return {r['column_name'].lower() for r in rows}


def _select_preferred_variant(variants: list[VariantInfo]) -> VariantInfo:
    """
    Select the best variant when multiple are available for a project.
    Prefer 'corrected' variants (e.g., FO3C > FO3), then alphabetical.
    """
    if len(variants) == 1:
        return variants[0]
    # Prefer names with 'C_' before the suffix (corrected)
    corrected = [v for v in variants if 'C_' in v.original_name]
    if len(corrected) == 1:
        return corrected[0]
    return sorted(variants, key=lambda v: v.original_name)[0]


def resolve_project_variables(
    project_id: int,
    canonical_map: dict[str, CanonicalVariable],
    project_var_set: set[str],
    available_columns: set[str],
) -> list[ProjectVariableResolution]:
    """
    For a project, resolve each canonical variable to the actual DB column.
    Only includes variables that exist in both the project and timeseries_data.
    """
    resolutions = []
    for canon_name, canon_var in sorted(canonical_map.items()):
        available_variants = [
            v for v in canon_var.variants
            if v.original_name.upper() in project_var_set
            and v.original_name.lower() in available_columns
        ]
        if not available_variants:
            continue
        preferred = _select_preferred_variant(available_variants)
        resolutions.append(ProjectVariableResolution(
            canonical_name=canon_name,
            source_columns=[v.original_name for v in available_variants],
            preferred_column=preferred.original_name,
        ))
    return resolutions


# ---------------------------------------------------------------------------
# Light variable mode
# ---------------------------------------------------------------------------

def build_light_mapping(
    canonical_map: dict[str, CanonicalVariable],
) -> dict[str, str]:
    """
    Map canonical variable names to light output names.

    Uses exact match first, then prefix match. For prefix matches that map
    multiple canonical names to the same light name (e.g., WIC->WI, WIX->WI),
    only the first match is kept.

    Returns dict: canonical_name -> light_output_name
    """
    canon_to_light: dict[str, str] = {}
    # Track which light names are already claimed (to avoid duplicates)
    claimed_light: dict[str, str] = {}  # light_name -> canonical_name that claimed it

    # Pass 1: exact matches (always win)
    for canon_name in sorted(canonical_map.keys()):
        if canon_name in LIGHT_VARS_EXACT:
            light_name = LIGHT_VARS_EXACT[canon_name]
            canon_to_light[canon_name] = light_name
            claimed_light[light_name] = canon_name

    # Pass 2: prefix matches
    for canon_name in sorted(canonical_map.keys()):
        if canon_name in canon_to_light:
            continue  # already matched exactly
        for prefix, light_name in LIGHT_VARS_PREFIX:
            if canon_name.startswith(prefix):
                if light_name not in claimed_light:
                    canon_to_light[canon_name] = light_name
                    claimed_light[light_name] = canon_name
                break

    return canon_to_light


def build_light_vocabulary(canon_to_light: dict[str, str]) -> UnifiedVocabulary:
    """Build a UnifiedVocabulary containing only light variable names."""
    light_vocab = UnifiedVocabulary()
    # Register unique light names in sorted order
    for light_name in sorted(set(canon_to_light.values())):
        group = LIGHT_GROUP_MAP.get(light_name, 'other')
        light_vocab._register(light_name, group=group)
    return light_vocab


def resolve_project_variables_light(
    project_id: int,
    canonical_map: dict[str, CanonicalVariable],
    canon_to_light: dict[str, str],
    project_var_set: set[str],
    available_columns: set[str],
) -> list[ProjectVariableResolution]:
    """
    Resolve variables for light mode. For each light target name, find
    which canonical variable(s) map to it, resolve to a DB column for this
    project, and return a resolution with canonical_name set to the light name.
    """
    # Group canonical names by their light output name
    light_to_canons: dict[str, list[str]] = defaultdict(list)
    for canon_name, light_name in canon_to_light.items():
        light_to_canons[light_name].append(canon_name)

    resolutions = []
    for light_name, canon_names in sorted(light_to_canons.items()):
        # Try each canonical name until we find one with data in this project
        best_variant = None
        all_source_cols = []
        for canon_name in canon_names:
            canon_var = canonical_map.get(canon_name)
            if canon_var is None:
                continue
            available_variants = [
                v for v in canon_var.variants
                if v.original_name.upper() in project_var_set
                and v.original_name.lower() in available_columns
            ]
            if available_variants:
                preferred = _select_preferred_variant(available_variants)
                all_source_cols.extend([v.original_name for v in available_variants])
                if best_variant is None:
                    best_variant = preferred

        if best_variant is not None:
            resolutions.append(ProjectVariableResolution(
                canonical_name=light_name,  # Use the light name
                source_columns=all_source_cols,
                preferred_column=best_variant.original_name,
            ))

    return resolutions


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def save_canonical_mapping(
    canonical_map: dict[str, CanonicalVariable],
    projects: list[dict],
    cache_dir: str,
) -> None:
    """Save canonical_mapping.json with full provenance."""

    # Build project name lookup
    project_name_by_id = {p['id']: p['project_name'] for p in projects}

    mapping_out = {}
    for canon_name, canon_var in sorted(canonical_map.items()):
        per_project = {}
        for v in canon_var.variants:
            for pid in v.project_ids:
                pname = project_name_by_id.get(pid, str(pid))
                if pname not in per_project:
                    per_project[pname] = v.original_name

        mapping_out[canon_name] = {
            'canonical_name': canon_name,
            'units': canon_var.units,
            'category': canon_var.category,
            'group': canon_var.group,
            'is_merged': canon_var.is_merged,
            'variants': [
                {
                    'original_name': v.original_name,
                    'suffix': v.suffix,
                    'units': v.units,
                    'long_name': v.long_name,
                    'n_projects': len(v.project_ids),
                }
                for v in canon_var.variants
            ],
            'per_project_source': per_project,
        }

    path = os.path.join(cache_dir, 'canonical_mapping.json')
    with open(path, 'w') as f:
        json.dump(mapping_out, f, indent=2)
    print(f"Saved: {path}")


def save_mapping_report(
    canonical_map: dict[str, CanonicalVariable],
    excluded_groups: set[str],
    cache_dir: str,
) -> None:
    """Generate a human-readable mapping report."""
    lines = [
        "CANONICAL VARIABLE MAPPING REPORT",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "=" * 60,
        "",
    ]

    # Merged variables
    merged = {k: v for k, v in canonical_map.items() if v.is_merged}
    lines.append(f"MERGED VARIABLES ({len(merged)} groups, units match across instruments):")
    for name, cv in sorted(merged.items()):
        variant_names = ', '.join(v.original_name for v in cv.variants)
        lines.append(f"  {name} ({cv.units}) <- {variant_names}")
    lines.append("")

    # Kept separate (multi-variant base names where units differed)
    # These show up as individual entries with the original name
    separate = {
        k: v for k, v in canonical_map.items()
        if not v.is_merged and v.variants[0].suffix is not None
    }
    lines.append(f"KEPT SEPARATE ({len(separate)} variables, units differ or unique instrument):")
    for name, cv in sorted(separate.items()):
        lines.append(f"  {name} ({cv.units}) [{cv.group}]")
    lines.append("")

    # No-suffix (already canonical)
    no_suffix = {
        k: v for k, v in canonical_map.items()
        if not v.is_merged and v.variants[0].suffix is None
    }
    lines.append(f"NO-SUFFIX VARIABLES ({len(no_suffix)} already canonical):")
    for name, cv in sorted(no_suffix.items()):
        long_name = cv.variants[0].long_name or ''
        lines.append(f"  {name} ({cv.units}) [{cv.group}] - {long_name}")
    lines.append("")

    # Excluded
    excluded = {k: v for k, v in canonical_map.items() if v.group in excluded_groups}
    lines.append(f"EXCLUDED ({len(excluded)} variables in {excluded_groups}):")
    for name in sorted(excluded.keys())[:30]:
        lines.append(f"  {name}")
    if len(excluded) > 30:
        lines.append(f"  ... and {len(excluded) - 30} more")
    lines.append("")

    # Statistics
    included = {k: v for k, v in canonical_map.items() if v.group not in excluded_groups}
    groups = defaultdict(list)
    for k, v in included.items():
        groups[v.group].append(k)
    lines.append("STATISTICS:")
    lines.append(f"  Total canonical variables: {len(canonical_map)}")
    lines.append(f"  Included (model input): {len(included)}")
    lines.append(f"  Excluded: {len(excluded)}")
    lines.append(f"  Merged groups: {len(merged)}")
    lines.append("")
    lines.append("GROUP SIZES (included only):")
    for group, vars in sorted(groups.items()):
        lines.append(f"  {group}: {len(vars)} variables")

    path = os.path.join(cache_dir, 'canonical_mapping_report.txt')
    with open(path, 'w') as f:
        f.write('\n'.join(lines))
    print(f"Saved: {path}")


# ---------------------------------------------------------------------------
# Normalization statistics
# ---------------------------------------------------------------------------

def find_wow_column(available_columns: set[str]) -> str | None:
    """Find a WOW (weight-on-wheels) column. 0=airborne, 1=ground."""
    for opt in ['wow_a', 'wow_a2']:
        if opt in available_columns:
            return opt
    return None


def find_tas_column(available_columns: set[str]) -> str | None:
    """Find a TAS (true airspeed) column in timeseries_data."""
    for opt in ['tasx', 'tas', 'tasf', 'true_airspeed']:
        if opt in available_columns:
            return opt
    return None


# ---------------------------------------------------------------------------
# Context columns: lat, lon, alt for spatiotemporal conditioning
# ---------------------------------------------------------------------------

CONTEXT_COLUMN_CANDIDATES = {
    'lat': ['gglat', 'lat', 'latitude'],
    'lon': ['gglon', 'lon', 'longitude'],
    'alt': ['ggalt', 'alt', 'altitude', 'palt'],
}

# Number of context features per timestep:
# lat, lon_sin, lon_cos, alt, tod_sin, tod_cos, doy_sin, doy_cos
N_CONTEXT_FEATURES = 8


def find_context_columns(available_columns: set[str]) -> dict[str, str | None]:
    """Find lat/lon/alt columns in the database."""
    result = {}
    for key, candidates in CONTEXT_COLUMN_CANDIDATES.items():
        result[key] = None
        for opt in candidates:
            if opt in available_columns:
                result[key] = opt
                break
    return result


def build_context_array(times: list, lat_vals: np.ndarray, lon_vals: np.ndarray,
                        alt_vals: np.ndarray) -> np.ndarray:
    """
    Build an [n_rows, 8] context array from raw spatiotemporal data.

    Channels: lat_norm, lon_sin, lon_cos, alt_norm, tod_sin, tod_cos, doy_sin, doy_cos
    """
    n = len(times)
    ctx = np.zeros((n, N_CONTEXT_FEATURES), dtype=np.float32)

    # Lat: normalize to [-1, 1]
    ctx[:, 0] = lat_vals / 90.0

    # Lon: sin/cos encoding (handles wraparound)
    lon_rad = np.deg2rad(lon_vals)
    ctx[:, 1] = np.sin(lon_rad)
    ctx[:, 2] = np.cos(lon_rad)

    # Alt: normalize by 15km (reasonable ceiling for research aircraft)
    ctx[:, 3] = alt_vals / 15000.0

    # Time-of-day: sin/cos from UTC hour (fractional)
    for i, t in enumerate(times):
        hour_frac = t.hour + t.minute / 60.0 + t.second / 3600.0
        ctx[i, 4] = np.sin(2.0 * np.pi * hour_frac / 24.0)
        ctx[i, 5] = np.cos(2.0 * np.pi * hour_frac / 24.0)

        # Day-of-year: sin/cos
        doy = t.timetuple().tm_yday
        ctx[i, 6] = np.sin(2.0 * np.pi * doy / 365.0)
        ctx[i, 7] = np.cos(2.0 * np.pi * doy / 365.0)

    return ctx


def compute_project_norm_stats(
    db_conn: DBConnection,
    project_id: int,
    variable_resolutions: list[ProjectVariableResolution],
    available_columns: set[str],
    min_tas: float = MIN_TAS,
    sample_per_flight: int = NORM_SAMPLE_PER_FLIGHT,
    clip_percentiles: tuple[float, float] = PERCENTILE_CLIP,
) -> dict[str, dict]:
    """
    Compute per-canonical-variable normalization statistics for one project.
    Returns dict: canonical_name -> {mean, std, valid, n_samples, source_column}
    """
    wow_col = find_wow_column(available_columns)
    tas_col = find_tas_column(available_columns)
    if wow_col:
        print(f"  Ground filter: WOW column '{wow_col}'")
    elif tas_col:
        print(f"  Ground filter: TAS column '{tas_col}' (WOW not available)")
    else:
        print(f"  WARNING: No ground filter available (no WOW or TAS column)")

    flights = db_conn.query(
        "SELECT id FROM flights WHERE project_id = %s ORDER BY id",
        (project_id,)
    )

    # Collect samples per canonical variable
    var_samples: dict[str, list[float]] = {r.canonical_name: [] for r in variable_resolutions}

    # Map source column (lowercase) -> canonical name
    col_to_canon: dict[str, str] = {}
    for r in variable_resolutions:
        col_to_canon[r.preferred_column.lower()] = r.canonical_name

    source_cols = list(col_to_canon.keys())
    filter_cols = []
    if wow_col:
        filter_cols.append(wow_col)
    if tas_col:
        filter_cols.append(tas_col)
    cols_to_fetch = list(set(filter_cols + source_cols))

    for flight in flights:
        flight_id = flight['id']
        cols_sql = ', '.join(cols_to_fetch)
        try:
            rows = db_conn.query(f"""
                SELECT {cols_sql}
                FROM timeseries_data
                WHERE flight_id = %s
                ORDER BY RANDOM()
                LIMIT %s
            """, (flight_id, sample_per_flight))
        except Exception as e:
            print(f"  Norm stats query error for flight {flight_id}: {e}")
            continue

        for row in rows:
            # Ground filter: prefer WOW, fall back to TAS
            if wow_col:
                wow = row.get(wow_col)
                if wow is not None and wow >= 0.5:  # on ground
                    continue
            elif tas_col:
                tas = row.get(tas_col, 0) or 0
                if tas < min_tas:
                    continue
            for col_lower, canon in col_to_canon.items():
                val = row.get(col_lower)
                if val is not None and val != -32767:
                    try:
                        if np.isfinite(val):
                            var_samples[canon].append(float(val))
                    except (TypeError, ValueError):
                        pass

    stats = {}
    for r in variable_resolutions:
        canon = r.canonical_name
        samples = var_samples.get(canon, [])
        if len(samples) >= 100:
            arr = np.array(samples)
            p_low, p_high = np.percentile(arr, list(clip_percentiles))
            clipped = arr[(arr >= p_low) & (arr <= p_high)]
            if len(clipped) >= 50:
                stats[canon] = {
                    'mean': float(np.mean(clipped)),
                    'std': float(np.std(clipped)),
                    'valid': True,
                    'n_samples': int(len(clipped)),
                    'source_column': r.preferred_column,
                }
            else:
                stats[canon] = {
                    'valid': False,
                    'reason': f'too few samples after clipping ({len(clipped)})',
                    'source_column': r.preferred_column,
                }
        else:
            stats[canon] = {
                'valid': False,
                'reason': f'only {len(samples)} samples',
                'source_column': r.preferred_column,
            }

    return stats


def compute_global_norm_stats(
    db_conn: DBConnection,
    projects: list[dict],
    project_resolutions: dict[int, list[ProjectVariableResolution]],
    available_columns: set[str],
    min_tas: float = MIN_TAS,
    sample_per_flight: int = NORM_SAMPLE_PER_FLIGHT,
    clip_percentiles: tuple[float, float] = PERCENTILE_CLIP,
) -> dict[str, dict]:
    """
    Compute normalization statistics across ALL projects.

    Pools samples from every project/flight into a single distribution per
    canonical variable, so normalized values are comparable across campaigns.
    """
    print("\nComputing GLOBAL normalization stats across all projects...")

    wow_col = find_wow_column(available_columns)
    tas_col = find_tas_column(available_columns)

    # Collect all unique canonical -> source column mappings
    all_canon_names: set[str] = set()
    for resolutions in project_resolutions.values():
        for r in resolutions:
            all_canon_names.add(r.canonical_name)

    var_samples: dict[str, list[float]] = {name: [] for name in all_canon_names}

    for project in projects:
        pid = project['id']
        pname = project['project_name']
        resolutions = project_resolutions.get(pid, [])
        if not resolutions:
            continue

        col_to_canon: dict[str, str] = {}
        for r in resolutions:
            col_to_canon[r.preferred_column.lower()] = r.canonical_name

        source_cols = list(col_to_canon.keys())
        filter_cols = []
        if wow_col:
            filter_cols.append(wow_col)
        if tas_col:
            filter_cols.append(tas_col)
        cols_to_fetch = list(set(filter_cols + source_cols))

        flights = db_conn.query(
            "SELECT id FROM flights WHERE project_id = %s ORDER BY id",
            (pid,)
        )

        for flight in flights:
            flight_id = flight['id']
            cols_sql = ', '.join(cols_to_fetch)
            try:
                rows = db_conn.query(f"""
                    SELECT {cols_sql}
                    FROM timeseries_data
                    WHERE flight_id = %s
                    ORDER BY RANDOM()
                    LIMIT %s
                """, (flight_id, sample_per_flight))
            except Exception:
                continue

            for row in rows:
                if wow_col:
                    wow = row.get(wow_col)
                    if wow is not None and wow >= 0.5:
                        continue
                elif tas_col:
                    tas = row.get(tas_col, 0) or 0
                    if tas < min_tas:
                        continue
                for col_lower, canon in col_to_canon.items():
                    val = row.get(col_lower)
                    if val is not None and val != -32767:
                        try:
                            if np.isfinite(val):
                                var_samples[canon].append(float(val))
                        except (TypeError, ValueError):
                            pass

        n_samples = sum(len(s) for s in var_samples.values())
        print(f"  {pname}: pooled ({n_samples} total samples so far)")

    # Compute stats from pooled samples
    stats = {}
    for canon in sorted(all_canon_names):
        samples = var_samples.get(canon, [])
        if len(samples) >= 100:
            arr = np.array(samples)
            p_low, p_high = np.percentile(arr, list(clip_percentiles))
            clipped = arr[(arr >= p_low) & (arr <= p_high)]
            if len(clipped) >= 50:
                stats[canon] = {
                    'mean': float(np.mean(clipped)),
                    'std': float(np.std(clipped)),
                    'valid': True,
                    'n_samples': int(len(clipped)),
                    'global': True,
                }
            else:
                stats[canon] = {
                    'valid': False,
                    'reason': f'too few samples after clipping ({len(clipped)})',
                    'global': True,
                }
        else:
            stats[canon] = {
                'valid': False,
                'reason': f'only {len(samples)} samples across all projects',
                'global': True,
            }

    valid_count = sum(1 for s in stats.values() if s.get('valid'))
    print(f"\nGlobal stats: {valid_count}/{len(stats)} variables valid")
    for canon, s in sorted(stats.items()):
        if s.get('valid'):
            print(f"  {canon:>10s}: mean={s['mean']:10.4f}, std={s['std']:10.4f} "
                  f"({s['n_samples']} samples)")

    return stats


# ---------------------------------------------------------------------------
# Window extraction with imputation
# ---------------------------------------------------------------------------

def extract_project_windows(
    db_conn: DBConnection,
    project_id: int,
    project_name: str,
    variable_resolutions: list[ProjectVariableResolution],
    vocab: UnifiedVocabulary,
    norm_stats: dict[str, dict],
    available_columns: set[str],
    window_size: int = WINDOW_SIZE,
    stride: int = STRIDE,
    min_tas: float = MIN_TAS,
    max_windows_per_flight: int = MAX_WINDOWS_PER_FLIGHT,
    min_avail_fraction: float = MIN_AVAIL_FRACTION,
) -> dict | None:
    """
    Extract normalized sliding windows for one project with imputation.

    Imputation strategy:
    - Partial gaps in a variable: fill with window mean of that variable
    - Fully empty variable in a window: data=0, availability=False
    - Absent variables (not in project): data=0, availability=False

    Returns dict with data, availability_mask, imputed_mask, flight_ids,
    project_ids, t_starts; or None if no windows extracted.
    """
    n_vars = len(vocab) - 2  # exclude PAD, UNK

    # Build column -> vocab index mapping for this project
    col_to_vidx: dict[str, int] = {}
    for r in variable_resolutions:
        if r.canonical_name in vocab.var_to_idx:
            vidx = vocab.var_to_idx[r.canonical_name] - 2  # offset past PAD, UNK
            if vidx >= 0:
                col_to_vidx[r.preferred_column.lower()] = vidx

    columns_to_query = list(col_to_vidx.keys())
    if not columns_to_query:
        return None

    wow_col = find_wow_column(available_columns)
    tas_col = find_tas_column(available_columns)

    flights = db_conn.query(
        "SELECT id, flight_number FROM flights WHERE project_id = %s ORDER BY id",
        (project_id,)
    )

    # Find context columns (lat/lon/alt) for spatiotemporal conditioning
    context_cols = find_context_columns(available_columns)
    has_context = all(v is not None for v in context_cols.values())
    if has_context:
        print(f"  Context columns: lat={context_cols['lat']}, "
              f"lon={context_cols['lon']}, alt={context_cols['alt']}")
    else:
        missing = [k for k, v in context_cols.items() if v is None]
        print(f"  WARNING: Missing context columns {missing}, context will be zeros")

    all_windows = []
    all_avail = []
    all_imputed = []
    all_context = []
    all_fids = []
    all_fnums = []
    all_pids = []
    all_ts = []

    for flight in tqdm(flights, desc=f"  {project_name}", leave=False):
        flight_id = flight['id']
        flight_number = flight.get('flight_number', 0)

        filter_cols = []
        if wow_col:
            filter_cols.append(wow_col)
        if tas_col:
            filter_cols.append(tas_col)
        # Add context columns to query
        ctx_cols_to_fetch = [v for v in context_cols.values() if v is not None]
        cols_to_fetch = list(set(
            ['time'] + filter_cols + columns_to_query + ctx_cols_to_fetch
        ))
        cols_sql = ', '.join(cols_to_fetch)

        try:
            rows = db_conn.query(f"""
                SELECT {cols_sql}
                FROM timeseries_data
                WHERE flight_id = %s
                ORDER BY time
            """, (flight_id,))
        except Exception as e:
            print(f"    Skipping flight {flight_id}: {e}")
            continue

        if len(rows) < window_size:
            continue

        n_rows = len(rows)
        times = [r['time'] for r in rows]

        # Build context arrays (lat/lon/alt + time features)
        def _safe_float(row, col, default=0.0):
            v = row.get(col)
            if v is None or v == -32767:
                return default
            try:
                fv = float(v)
                return fv if np.isfinite(fv) else default
            except (TypeError, ValueError):
                return default

        lat_vals = np.array([_safe_float(r, context_cols['lat']) for r in rows],
                            dtype=np.float32) if context_cols['lat'] else np.zeros(n_rows, dtype=np.float32)
        lon_vals = np.array([_safe_float(r, context_cols['lon']) for r in rows],
                            dtype=np.float32) if context_cols['lon'] else np.zeros(n_rows, dtype=np.float32)
        alt_vals = np.array([_safe_float(r, context_cols['alt']) for r in rows],
                            dtype=np.float32) if context_cols['alt'] else np.zeros(n_rows, dtype=np.float32)

        flight_context = build_context_array(times, lat_vals, lon_vals, alt_vals)

        # Build raw data and measured mask
        raw_data = np.full((n_rows, n_vars), np.nan, dtype=np.float32)
        measured = np.zeros((n_rows, n_vars), dtype=bool)

        # Build ground filter arrays: prefer WOW, fall back to TAS
        if wow_col:
            wow_vals = np.array(
                [0.0 if r.get(wow_col) is None else float(r.get(wow_col))
                 for r in rows], dtype=np.float32
            )
        else:
            wow_vals = None

        if tas_col:
            tas_vals = np.array([r.get(tas_col, 0) or 0 for r in rows], dtype=np.float32)
        else:
            tas_vals = None

        for col_lower, vidx in col_to_vidx.items():
            for i, row in enumerate(rows):
                val = row.get(col_lower)
                if val is not None and val != -32767:
                    try:
                        if np.isfinite(val):
                            raw_data[i, vidx] = val
                            measured[i, vidx] = True
                    except (TypeError, ValueError):
                        pass

        # Normalize raw data (in-place, only where measured), clip to [-10, 10]
        for r in variable_resolutions:
            canon = r.canonical_name
            s = norm_stats.get(canon, {})
            if s.get('valid'):
                vidx = vocab.var_to_idx[canon] - 2
                if vidx >= 0:
                    std = s['std']
                    if std > 1e-8:
                        mask = measured[:, vidx]
                        raw_data[mask, vidx] = (raw_data[mask, vidx] - s['mean']) / std
                        raw_data[mask, vidx] = np.clip(raw_data[mask, vidx], -10.0, 10.0)

        # Extract sliding windows with imputation
        flight_windows = []
        for start_idx in range(0, n_rows - window_size + 1, stride):
            end_idx = start_idx + window_size

            # Ground filter: prefer WOW (0=airborne, 1=ground), fall back to TAS
            if wow_vals is not None:
                # Skip if >20% of window is on ground (WOW >= 0.5)
                if np.mean(wow_vals[start_idx:end_idx] >= 0.5) > 0.2:
                    continue
            elif tas_vals is not None:
                if np.mean(tas_vals[start_idx:end_idx] >= min_tas) < 0.8:
                    continue

            w_raw = raw_data[start_idx:end_idx, :]       # [W, V]
            w_measured = measured[start_idx:end_idx, :]   # [W, V]

            # Skip windows with too little data overall
            if w_measured.mean() < min_avail_fraction:
                continue

            # Imputation: for each variable, fill NaN with window mean
            w_data = np.copy(w_raw)
            w_avail = np.copy(w_measured)
            w_imputed = np.zeros_like(w_measured)

            for vidx in range(n_vars):
                col_measured = w_measured[:, vidx]
                n_measured = col_measured.sum()

                if n_measured == 0:
                    # Tier 2: fully empty variable in this window
                    w_data[:, vidx] = 0.0
                    # avail stays False, imputed stays False
                elif n_measured < window_size:
                    # Tier 1: partial gaps -- fill with window mean
                    window_mean = w_raw[col_measured, vidx].mean()
                    missing_mask = ~col_measured
                    w_data[missing_mask, vidx] = window_mean
                    w_avail[missing_mask, vidx] = True
                    w_imputed[missing_mask, vidx] = True
                # else: fully measured, nothing to do

            # Replace any remaining NaN with 0 (shouldn't happen, but safety)
            w_data = np.nan_to_num(w_data, nan=0.0)

            # Extract context window
            w_context = flight_context[start_idx:end_idx, :]  # [W, 8]

            flight_windows.append({
                'data': w_data.astype(np.float32),
                'avail': w_avail,
                'imputed': w_imputed,
                'context': w_context,
                'flight_id': flight_id,
                'flight_number': flight_number,
                't_start': str(times[start_idx]),
            })

        # Limit windows per flight
        if len(flight_windows) > max_windows_per_flight:
            indices = np.random.choice(
                len(flight_windows), max_windows_per_flight, replace=False
            )
            flight_windows = [flight_windows[i] for i in sorted(indices)]

        for w in flight_windows:
            all_windows.append(w['data'])
            all_avail.append(w['avail'])
            all_imputed.append(w['imputed'])
            all_context.append(w['context'])
            all_fids.append(w['flight_id'])
            all_fnums.append(w['flight_number'])
            all_pids.append(project_id)
            all_ts.append(w['t_start'])

    if not all_windows:
        return None

    return {
        'data': np.array(all_windows, dtype=np.float32),
        'availability_mask': np.array(all_avail, dtype=bool),
        'imputed_mask': np.array(all_imputed, dtype=bool),
        'context': np.array(all_context, dtype=np.float32),
        'flight_ids': np.array(all_fids, dtype=np.int32),
        'flight_numbers': np.array(all_fnums, dtype=object),
        'project_ids': np.array(all_pids, dtype=np.int32),
        't_starts': np.array(all_ts, dtype=object),
    }


# ---------------------------------------------------------------------------
# Unified metadata
# ---------------------------------------------------------------------------

def save_unified_metadata(
    vocab: UnifiedVocabulary,
    canonical_map: dict[str, CanonicalVariable],
    project_summaries: dict[str, dict],
    excluded_groups: set[str],
    cache_dir: str,
    args,
    global_norm: bool = False,
) -> None:
    """Save the master unified_metadata.json."""

    # Build variable groups from vocab
    variable_groups: dict[str, list[str]] = defaultdict(list)
    for var_name, group in vocab.group_map.items():
        if var_name not in ('<PAD>', '<UNK>') and group != 'special':
            variable_groups[group].append(var_name)

    total_windows = sum(p.get('n_windows', 0) for p in project_summaries.values())

    meta = {
        'export_version': '2.0',
        'export_date': datetime.now(timezone.utc).isoformat(),
        'light_mode': getattr(args, 'light', False),
        'window_size': args.window_size,
        'stride': args.stride,
        'ground_filter': 'WOW (weight-on-wheels, 0=airborne) with TAS fallback',
        'min_tas_fallback': MIN_TAS,
        'total_projects': len(project_summaries),
        'total_windows': total_windows,
        'vocab_size': len(vocab),
        'n_canonical_variables': len(vocab) - 2,
        'projects': {
            pname: {
                'id': info['id'],
                'aircraft': info.get('aircraft'),
                'year': info.get('year'),
                'n_flights': info.get('n_flights', 0),
                'n_windows': info.get('n_windows', 0),
                'n_variables': len(info.get('variables', [])),
            }
            for pname, info in sorted(project_summaries.items())
        },
        'variable_groups': {
            group: sorted(vars)
            for group, vars in sorted(variable_groups.items())
        },
        'backbone_group': 'atmospheric_state',
        'normalization': 'global' if global_norm else 'per-project',
        'excluded_groups': sorted(excluded_groups),
        'n_context_features': N_CONTEXT_FEATURES,
        'context_channels': [
            'lat_norm', 'lon_sin', 'lon_cos', 'alt_norm',
            'tod_sin', 'tod_cos', 'doy_sin', 'doy_cos',
        ],
    }

    path = os.path.join(cache_dir, 'unified_metadata.json')
    with open(path, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"Saved: {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description='Export all projects for MAE training',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        '--cache-dir', default=DEFAULT_CACHE_DIR,
        help=f'Output directory (default: {DEFAULT_CACHE_DIR})',
    )
    parser.add_argument(
        '--projects', nargs='*', default=None,
        help='Specific project names to export (default: all)',
    )
    parser.add_argument(
        '--force', action='store_true',
        help='Recompute even if cached files exist',
    )
    parser.add_argument(
        '--dry-run', action='store_true',
        help='Only build canonical mapping, skip window extraction',
    )
    parser.add_argument(
        '--light', action='store_true',
        help='Export only ~21 core variables (reduced memory for training)',
    )
    parser.add_argument(
        '--global-norm', action='store_true',
        help='Use global normalization stats across all projects (recommended for clustering)',
    )
    parser.add_argument('--window-size', type=int, default=WINDOW_SIZE)
    parser.add_argument('--stride', type=int, default=STRIDE)
    parser.add_argument('--max-windows-per-flight', type=int, default=MAX_WINDOWS_PER_FLIGHT)
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    # Default to cache_light/ for light mode if user didn't specify
    if args.light and args.cache_dir == DEFAULT_CACHE_DIR:
        cache_dir = './cache_light'
    else:
        cache_dir = args.cache_dir
    os.makedirs(cache_dir, exist_ok=True)

    mode_str = " [LIGHT]" if args.light else ""
    print("=" * 60)
    print(f"CONVERGENCE LANDSCAPE: UNIFIED CACHE EXPORT{mode_str}")
    print("=" * 60)

    # 1. Connect to database
    db_conn = DBConnection(load_db_url())
    print("Connected to database.")

    # 2. Discover projects
    all_projects = discover_all_projects(db_conn)
    print(f"\nFound {len(all_projects)} projects with flights:")
    for p in all_projects:
        print(f"  {p['project_name']:20s} ({p['aircraft'] or '?':6s}, {p.get('year') or '?'}) "
              f"- {p['n_flights']} flights")

    # Filter to requested projects if specified
    if args.projects:
        requested = {n.upper() for n in args.projects}
        projects = [p for p in all_projects if p['project_name'].upper() in requested]
        not_found = requested - {p['project_name'].upper() for p in projects}
        if not_found:
            print(f"\nWARNING: Projects not found: {not_found}")
        print(f"\nFiltered to {len(projects)} requested projects.")
    else:
        projects = all_projects

    if not projects:
        print("ERROR: No projects to process!")
        sys.exit(1)

    # 3. Load all variable metadata
    print("\nLoading variable metadata...")
    all_metadata = load_all_variable_metadata(db_conn)
    print(f"Total variables in metadata: {len(all_metadata)}")

    # 4. Get available columns in timeseries_data
    available_columns = get_timeseries_columns(db_conn)
    print(f"Total columns in timeseries_data: {len(available_columns)}")

    # 5. Build canonical mapping
    print("\nBuilding canonical variable mapping...")
    canonical_map = build_equivalence_groups(all_metadata)
    n_merged = sum(1 for v in canonical_map.values() if v.is_merged)
    print(f"Canonical variables: {len(canonical_map)} ({n_merged} merged groups)")

    # 6. Filter out excluded categories
    filtered_map = {
        k: v for k, v in canonical_map.items()
        if v.group not in EXCLUDED_CATEGORIES
    }
    print(f"After excluding {EXCLUDED_CATEGORIES}: {len(filtered_map)} variables")

    # 7. Build vocabulary (light or full)
    canon_to_light = None
    if args.light:
        print("\n[LIGHT MODE] Building reduced vocabulary (~21 variables)...")
        canon_to_light = build_light_mapping(filtered_map)
        vocab = build_light_vocabulary(canon_to_light)
        print(f"Light mapping: {len(canon_to_light)} canonical -> "
              f"{len(set(canon_to_light.values()))} light variables")
        for light_name in sorted(set(canon_to_light.values())):
            sources = [c for c, l in canon_to_light.items() if l == light_name]
            print(f"  {light_name} <- {', '.join(sources)}")
    else:
        vocab = UnifiedVocabulary()
        vocab.register_canonical_variables(filtered_map, EXCLUDED_CATEGORIES)

    vocab_path = os.path.join(cache_dir, 'vocab.json')
    vocab.save(vocab_path)
    print(f"Vocabulary size: {len(vocab)} (saved: {vocab_path})")

    # 8. Save canonical mapping and report
    save_canonical_mapping(canonical_map, all_projects, cache_dir)
    save_mapping_report(canonical_map, EXCLUDED_CATEGORIES, cache_dir)

    # Group summary
    if args.light:
        groups = defaultdict(int)
        for light_name in set(canon_to_light.values()):
            g = LIGHT_GROUP_MAP.get(light_name, 'other')
            groups[g] += 1
    else:
        groups = defaultdict(int)
        for v in filtered_map.values():
            groups[v.group] += 1
    print("\nVariable groups:")
    for group, count in sorted(groups.items()):
        print(f"  {group}: {count}")

    if args.dry_run:
        print("\n[DRY RUN] Stopping before data extraction.")
        print("Review canonical_mapping_report.txt and canonical_mapping.json")
        return

    # 9. Resolve variables for all projects first (needed for global norm)
    print("\n" + "=" * 60)
    print("RESOLVING VARIABLES")
    print("=" * 60)

    project_resolutions: dict[int, list] = {}
    project_var_sets: dict[int, set] = {}

    for project in projects:
        pid = project['id']
        pname = project['project_name']
        project_var_set = get_project_variable_set(db_conn, pid)
        project_var_sets[pid] = project_var_set

        if args.light and canon_to_light is not None:
            resolutions = resolve_project_variables_light(
                pid, filtered_map, canon_to_light,
                project_var_set, available_columns
            )
        else:
            resolutions = resolve_project_variables(
                pid, filtered_map, project_var_set, available_columns
            )

        if resolutions:
            project_resolutions[pid] = resolutions
            print(f"  {pname}: {len(resolutions)} variables resolved")
        else:
            print(f"  {pname}: no matching variables, will skip")

    # 9b. Compute normalization stats (global or per-project)
    global_norm_stats = None
    if args.global_norm:
        global_stats_path = os.path.join(cache_dir, 'global_norm_stats.json')
        if os.path.exists(global_stats_path) and not args.force:
            print(f"\nLoading cached global norm stats: {global_stats_path}")
            with open(global_stats_path) as f:
                global_norm_stats = json.load(f)
        else:
            global_norm_stats = compute_global_norm_stats(
                db_conn, projects, project_resolutions, available_columns
            )
            with open(global_stats_path, 'w') as f:
                json.dump(global_norm_stats, f, indent=2)
            print(f"Saved: {global_stats_path}")

    # 9c. Process each project
    print("\n" + "=" * 60)
    print("PROCESSING PROJECTS")
    print("=" * 60)

    project_summaries = {}

    for project in projects:
        pid = project['id']
        pname = project['project_name']
        project_dir = os.path.join(cache_dir, 'projects', pname)
        os.makedirs(project_dir, exist_ok=True)

        print(f"\n--- {pname} (id={pid}, {project['aircraft'] or '?'}, "
              f"{project['n_flights']} flights) ---")

        resolutions = project_resolutions.get(pid)
        if not resolutions:
            print(f"  No matching variables, skipping.")
            continue

        if args.light and canon_to_light is not None:
            n_target = len(set(canon_to_light.values()))
        else:
            n_target = len(filtered_map)
        print(f"  Resolved {len(resolutions)}/{n_target} "
              f"{'light' if args.light else 'canonical'} variables")

        # Normalization stats: global or per-project
        if global_norm_stats is not None:
            norm_stats = global_norm_stats
            print(f"  Using global normalization stats")
        else:
            stats_path = os.path.join(project_dir, 'norm_stats.json')
            if os.path.exists(stats_path) and not args.force:
                print(f"  Loading cached norm stats: {stats_path}")
                with open(stats_path) as f:
                    norm_stats = json.load(f)
            else:
                print(f"  Computing per-project normalization stats...")
                norm_stats = compute_project_norm_stats(
                    db_conn, pid, resolutions, available_columns
                )
                with open(stats_path, 'w') as f:
                    json.dump(norm_stats, f, indent=2)
                print(f"  Saved: {stats_path}")

        valid_count = sum(1 for s in norm_stats.values() if s.get('valid'))
        print(f"  Valid stats: {valid_count}/{len(norm_stats)}")

        # 9c. Extract windows (with caching)
        windows_path = os.path.join(project_dir, 'windows.npz')
        if os.path.exists(windows_path) and not args.force:
            print(f"  Loading cached windows: {windows_path}")
            cached = np.load(windows_path, allow_pickle=True)
            n_windows = cached['data'].shape[0]
        else:
            print(f"  Extracting windows...")
            result = extract_project_windows(
                db_conn, pid, pname, resolutions, vocab, norm_stats,
                available_columns,
                window_size=args.window_size,
                stride=args.stride,
                max_windows_per_flight=args.max_windows_per_flight,
            )
            if result is None:
                print(f"  No windows extracted, skipping.")
                continue

            np.savez_compressed(
                windows_path,
                data=result['data'],
                availability_mask=result['availability_mask'],
                imputed_mask=result['imputed_mask'],
                context=result['context'],
                flight_ids=result['flight_ids'],
                flight_numbers=result['flight_numbers'],
                project_ids=result['project_ids'],
                t_starts=result['t_starts'],
            )
            n_windows = result['data'].shape[0]
            n_imputed = result['imputed_mask'].sum()
            n_total = result['availability_mask'].sum()
            impute_pct = 100.0 * n_imputed / max(n_total, 1)
            size_mb = os.path.getsize(windows_path) / 1e6
            print(f"  Saved: {windows_path} ({size_mb:.1f} MB)")
            print(f"  Windows: {n_windows}, shape: {result['data'].shape}")
            print(f"  Imputed: {impute_pct:.1f}% of available data points")

        # 9d. Save project info
        project_info = {
            'id': pid,
            'name': pname,
            'aircraft': project.get('aircraft'),
            'year': project.get('year'),
            'n_flights': project['n_flights'],
            'n_windows': int(n_windows),
            'variables': [r.canonical_name for r in resolutions],
            'variable_sources': {
                r.canonical_name: r.preferred_column for r in resolutions
            },
        }
        info_path = os.path.join(project_dir, 'project_info.json')
        with open(info_path, 'w') as f:
            json.dump(project_info, f, indent=2)

        project_summaries[pname] = project_info

    # 10. Save unified metadata
    print("\n" + "=" * 60)
    save_unified_metadata(
        vocab, canonical_map, project_summaries, EXCLUDED_CATEGORIES,
        cache_dir, args,
        global_norm=args.global_norm,
    )

    # Final summary
    total_windows = sum(p.get('n_windows', 0) for p in project_summaries.values())
    print(f"\nEXPORT COMPLETE")
    print(f"  Projects processed: {len(project_summaries)}")
    print(f"  Total windows: {total_windows}")
    print(f"  Vocabulary size: {len(vocab)}")
    print(f"  Cache directory: {cache_dir}")
    print()
    print("Files:")
    for root, dirs, files in os.walk(cache_dir):
        for fname in sorted(files):
            fpath = os.path.join(root, fname)
            size_mb = os.path.getsize(fpath) / 1e6
            rel = os.path.relpath(fpath, cache_dir)
            print(f"  {rel:50s} ({size_mb:.1f} MB)")


if __name__ == '__main__':
    main()
