# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a research project developing a Masked Autoencoder (MAE) for self-supervised learning on NCAR Research Aviation Facility (RAF) aircraft timeseries data. The goal is to build cross-project embeddings from atmospheric science flight data (projects like CGWAVES and GOTHIC).

## Running the Notebook

The main code is in `Convergence_MAE.ipynb`, designed to run in Google Colab.

**Setup:**
1. Add database connection string to Colab Secrets as `AIRCRAFT_DB_URL`
2. Mount Google Drive (data is cached to `MyDrive/convergence_mae_cache/`)
3. Use GPU runtime (T4 or better) for training

**Cell structure:**
1. Dependencies and imports
2. Google Drive mounting
3. Database connection (DBConnection wrapper class)
4. Project discovery (finds project by name, e.g., GOTHAAM)
5. Variable groups from database categories
6. VariableVocabulary class
7. Normalization stats computation (cached to Drive)
8. AircraftSSLDataset with all helper methods
9. AircraftMAE model
10. Training loop with checkpointing
11. Embedding extraction and analysis

**Cached files** (in Google Drive):
- `vocab.json` - Variable vocabulary
- `norm_stats_{PROJECT_ID}.json` - Per-variable normalization statistics
- `model_{PROJECT_ID}_best.pt` - Best model checkpoint
- `embeddings_{PROJECT_ID}.npz` - Extracted embeddings

## Architecture

**VariableVocabulary**: Central registry mapping variable names to embedding indices across all projects. Supports incremental addition of new projects without retraining embeddings for existing variables. Special tokens: `<PAD>`, `<UNK>`.

**AircraftSSLDataset**: PyTorch Dataset that:
- Builds sliding windows (30s default, 5s stride) from flight timeseries
- Excludes ground data (TAS < 50 m/s)
- Applies quality masks from RAF data flags
- Handles RAF missing data code (-32767)
- Normalizes per-project using percentile-clipped statistics

**AircraftMAE**: Transformer encoder-decoder model:
- Per-variable + temporal positional embeddings
- Group-level masking (60% prob) + variable-level masking (30% prob)
- Reconstructs only at masked positions with available data
- `get_embedding()` returns mean-pooled encoder output for downstream tasks

## Key Domain Concepts

- **Variable groups**: atmospheric_state (backbone, never fully masked), aerosol, chemistry, cloud_and_precip, radiation. Navigation variables excluded from model input.
- **Platform sensitivity**: Some variables (tasf, qcxc, alt, vspd) differ significantly between C-130 and GV aircraft. Others (atx, theta, mr) are platform-invariant and serve as cross-project anchors.
- **Quality masks**: Applied per-flight to mark bad data periods by instrument group.

## Database Schema (PostgreSQL)

The RAF timeseries data is stored in PostgreSQL with the following structure:

**Core Tables**:
- `projects` - Campaign metadata (id, project_name, aircraft, year, status)
- `flights` - Flight records (id, project_id, flight_number, flight_date)
- `timeseries_data` - Main data table with ~1300+ variable columns, keyed by (flight_id, time)
- `variable_metadata` - Variable definitions (variable_name, clean_name, long_name, units, category)
- `variable_projects` - Many-to-many mapping of which variables exist in each project
- `instrument_bins` - Bin definitions for size distribution instruments
- `size_distribution_data` - Particle size distributions (flight_id, time, instrument_bin_id, concentration_values)

**Key Variable Categories** (from variable_metadata.category):
- Atmospheric State: atx, theta, thetav, mr, dpxc, psxc, rhum
- Navigation: lat, lon, alt, gglat, gglon, ggalt, tasf, gspd
- Chemistry: co_pic, o3_acom, no_acom, no2_acom, ch4_pic
- Aerosol: oa_ams, so4_ams, nh4_ams, no3_ams, concu_ro
- Cloud/Precip: plwcc, concd_lpo, dbard_lpo (CDP/cloud droplet probes)
- Radiation: rstb, rstt, irtc, irtv

**Important Conventions**:
- Missing data code: -32767
- Timestamps: `timestamp with time zone`
- Variable suffixes indicate instrument source (e.g., `_ams`, `_pic`, `_toga`, `_lpo`)

## Validation Tests

Located in the notebook - verify that embeddings capture physical phenomena (diurnal cycles, aerosol gradients, cloud properties) rather than platform/campaign artifacts. Key metric: platform leakage accuracy should approach chance (50%) after domain adversarial training.
