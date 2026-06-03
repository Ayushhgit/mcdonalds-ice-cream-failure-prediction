# Dataset Summary Report

## Overview
- **File:** mcdonalds_dataset.csv
- **Dataset Type:** McDonald's Ice Cream Machine Status Snapshot
- **Total Records:** 16,671
- **Total Features:** 11
- **Collection Date:** Recent snapshot (last checked in last ~150 minutes)

## Dataset Statistics

### Shape
- **Rows:** 16,671
- **Columns:** 11

### Target Variable: `is_broken`
| Status | Count | Percentage |
|--------|-------|-----------|
| Working (False) | 14,814 | 88.86% |
| Broken (True) | 1,857 | 11.14% |
| **Total** | **16,671** | **100.00%** |

**Class Imbalance:** The dataset is imbalanced with ~11% broken machines. This requires appropriate handling during modeling.

### Active Machines
| Status | Count | Percentage |
|--------|-------|-----------|
| Active (True) | 16,352 | 98.09% |
| Inactive (False) | 319 | 1.91% |

### Status Field (`dot` - Status Indicator)
| Status | Count | Percentage |
|--------|-------|-----------|
| working | 14,495 | 86.95% |
| broken | 1,857 | 11.14% |
| inactive | 319 | 1.91% |

## Geographic Coverage

### By Country
| Country | Count | Percentage |
|---------|-------|-----------|
| USA | 12,725 | 76.33% |
| CA (Canada) | 1,396 | 8.37% |
| UK | 1,288 | 7.73% |
| DE (Germany) | 1,262 | 7.57% |

### US State Distribution (Top 15)
| State | Count |
|-------|-------|
| CA | 1,158 |
| TX | 1,056 |
| FL | 819 |
| IL | 626 |
| OH | 585 |
| NY | 560 |
| MI | 501 |
| PA | 456 |
| NC | 440 |
| GA | 421 |
| VA | 380 |
| IN | 329 |
| TN | 308 |
| MO | 295 |
| WI | 281 |

### City Distribution
- **Unique Cities:** 6,697
- **Cities Missing Data:** 8

### Store Locations
- **Unique Store Addresses:** 16,606
- **Most Common Address:** London Road (4 occurrences)

## Geographic Coordinates

### Latitude
- Min: -159.368738
- Max: 14.968594
- Mean: -76.600800
- Std Dev: 37.309030

### Longitude  
- Min: 19.517590
- Max: 64.859406
- Mean: 40.406232
- Std Dev: 7.250517

### Altitude
- All values: [0] (constant at 0)

## Temporal Information

### Last Checked
- The `last_checked` field contains relative times (e.g., "Checked 142 minutes ago")
- Time range observed: approximately 142-151 minutes ago
- This indicates a **snapshot** of machine status at approximately the same point in time
- **No time-series data available** - this is a cross-sectional dataset

### Sample `last_checked` Values
['Checked 142 minutes ago', 'Checked 143 minutes ago', 'Checked 144 minutes ago', 'Checked 145 minutes ago', 'Checked 146 minutes ago']

## Missing Values Analysis

| Column | Missing Count | Missing % | Notes |
|--------|---------------|---------:|-------|
| lat | 0 | 0.00% | Complete |
| lon | 0 | 0.00% | Complete |
| alt | 0 | 0.00% | Complete |
| is_broken | 0 | 0.00% | Complete |
| is_active | 0 | 0.00% | Complete |
| dot | 0 | 0.00% | Complete |
| state | 3946 | 23.67% | Missing for non-USA locations |
| city | 8 | 0.05% | Minimal missing |
| street | 0 | 0.00% | Complete |
| country | 0 | 0.00% | Complete |
| last_checked | 0 | 0.00% | Complete |

## Key Findings

1. **Cross-Sectional Data:** This is a snapshot at a single point in time (~150 minutes ago), NOT time-series data
2. **Class Imbalance:** 88.86% working vs 11.14% broken - typical for real-world machine failures
3. **Global Coverage:** Data spans 4 countries with heavy USA focus (76%)
4. **Complete Geospatial Data:** All latitude/longitude coordinates present - enables location-based features
5. **No Temporal History:** Cannot build time-series models; must rely on geographic and spatial features
6. **Redundant Status Fields:** `is_broken`, `is_active`, and `dot` appear to be derived from each other

## Implications for Modeling

- **Prediction Task:** Binary classification - predict if a machine is broken based on location and current status
- **Available Features:** Geographic coordinates, location (country/state/city), and current operational status
- **Limitations:** No time-series data; no historical machine maintenance records; no temporal trends
- **Geographic Approach:** Models will need to capture geographic patterns in machine breakdowns
- **Class Imbalance Handling:** Will need techniques like SMOTE, class weights, or threshold optimization

---
Generated: 2026-06-01 16:03:07
