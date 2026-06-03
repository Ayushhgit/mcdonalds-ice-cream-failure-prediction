# Data Dictionary

## Overview
This document describes every column in the McDonald's Ice Cream Machine dataset.

---

## Column Definitions

### 1. `lat` (Latitude)
- **Type:** Float64
- **Range:** -159.37 to 64.86
- **Meaning:** Geographic latitude coordinate of the McDonald's location
- **Unit:** Decimal degrees
- **Missing Values:** None (0%)
- **Use:** Geospatial feature for location-based modeling
- **Example Values:** 40.7188, 40.7288, 40.7292

### 2. `lon` (Longitude)
- **Type:** Float64
- **Range:** -159.37 to 14.97
- **Meaning:** Geographic longitude coordinate of the McDonald's location
- **Unit:** Decimal degrees
- **Missing Values:** None (0%)
- **Use:** Geospatial feature for location-based modeling; paired with `lat` for location
- **Example Values:** -73.9883, -74.0051, -73.9934

### 3. `alt` (Altitude)
- **Type:** Integer64
- **Values:** 0 (constant for all records)
- **Meaning:** Altitude above sea level
- **Unit:** Meters (likely)
- **Missing Values:** None (0%)
- **Note:** All values are 0; this feature provides no predictive value and can be dropped
- **Use:** Not recommended for modeling

### 4. `is_broken` [TARGET VARIABLE]
- **Type:** Boolean
- **Values:** True (broken), False (working)
- **Distribution:**
  - False: 14,814 (88.86%) - Working machines
  - True: 1,857 (11.14%) - Broken machines
- **Missing Values:** None (0%)
- **Meaning:** Whether the ice cream machine is currently broken/non-functional
- **Use:** Primary prediction target for classification models
- **Class Imbalance:** Yes - imbalanced with ~11% positive class

### 5. `is_active` (Active Status)
- **Type:** Boolean
- **Values:** True (active), False (inactive)
- **Distribution:**
  - True: 16,352 (98.08%) - Active locations
  - False: 319 (1.92%) - Inactive locations
- **Missing Values:** None (0%)
- **Meaning:** Whether the McDonald's location is currently active/open for service
- **Use:** Can be feature; helps distinguish closed vs. open locations
- **Relationship:** Should not be broken if inactive (by definition)

### 6. `dot` (Status Indicator)
- **Type:** Categorical (String)
- **Values:** 'working', 'broken', 'inactive'
- **Distribution:**
  - 'working': 14,495 (86.95%)
  - 'broken': 1,857 (11.14%)
  - 'inactive': 319 (1.91%)
- **Missing Values:** None (0%)
- **Meaning:** Derived status field that combines `is_broken` and `is_active` information
- **Use:** Appears to be redundant with `is_broken` and `is_active`; can be used for validation or dropped
- **Note:** This is a concatenated/derived field from boolean columns

### 7. `state` (US State)
- **Type:** Categorical (String)
- **Number of Unique Values:** 52 (50 states + DC + possibly one other)
- **Missing Values:** 3,946 (23.65%) - Missing for non-USA locations
- **Meaning:** US state code where the McDonald's location is situated
- **Use:** Geographic feature for USA locations; helps capture regional patterns
- **Top States:** CA (1,158), TX (1,056), FL (819), IL (626), OH (585)
- **Examples:** 'CA', 'TX', 'NY', 'FL'

### 8. `city` (City Name)
- **Type:** Categorical (String)
- **Number of Unique Values:** 6,697
- **Missing Values:** 8 (0.05%) - Minimal missing data
- **Meaning:** Name of the city where the McDonald's location is situated
- **Use:** High-cardinality geographic feature; useful for location clustering
- **Examples:** 'New York', 'Los Angeles', 'Chicago'
- **Note:** High cardinality may require grouping or encoding for modeling

### 9. `street` (Street Address)
- **Type:** Categorical (String)
- **Number of Unique Values:** 16,606 (nearly unique for each record)
- **Missing Values:** None (0%)
- **Meaning:** Street address of the McDonald's location (street name + number)
- **Use:** Location identifier; typically dropped from modeling (too sparse)
- **Examples:** '114 Delancey St', '208 Varick St', '724 Broadway'
- **Note:** Does not include full address (city/state/country); serves as location identifier

### 10. `country` (Country Code)
- **Type:** Categorical (String)
- **Values:** 'USA', 'CA' (Canada), 'UK' (United Kingdom), 'DE' (Germany)
- **Distribution:**
  - 'USA': 12,725 (76.32%)
  - 'CA': 1,396 (8.37%)
  - 'UK': 1,288 (7.72%)
  - 'DE': 1,262 (7.57%)
- **Missing Values:** None (0%)
- **Meaning:** Country code where the McDonald's location is situated
- **Use:** Important feature; machine breakdown patterns may differ by country
- **Note:** Uses different encoding ('CA' for Canada, 'DE' for Germany, 'UK' for United Kingdom)

### 11. `last_checked` (Last Check Time)
- **Type:** Categorical (String) / Time reference
- **Format:** Relative time string (e.g., "Checked 142 minutes ago")
- **Range:** Approximately 142-151 minutes ago
- **Missing Values:** None (0%)
- **Meaning:** When the machine status was last checked relative to data collection time
- **Use:** Indicates data freshness; shows this is a snapshot dataset
- **Examples:** 'Checked 142 minutes ago', 'Checked 150 minutes ago'
- **Note:** All values are within a 10-minute window, confirming simultaneous collection

---

## Data Type Summary

| Type | Count | Columns |
|------|-------|---------|
| Numeric (Float64) | 2 | lat, lon |
| Numeric (Int64) | 1 | alt |
| Boolean | 2 | is_broken, is_active |
| Categorical (String) | 6 | dot, state, city, street, country, last_checked |

---

## Feature Classification for Modeling

### Geographic Features
- `lat`, `lon` - Precise location coordinates
- `country`, `state`, `city` - Administrative location

### Status Features  
- `is_broken` - **TARGET VARIABLE**
- `is_active` - Operational status of location
- `dot` - Derived status field

### Temporal Features
- `last_checked` - Data collection time reference

### Unused Features
- `alt` - Constant value; no predictive power
- `street` - Too sparse (16,606 unique values for 16,671 records)

---

## Data Quality Notes

1. **Complete Data:** Except for `state` (missing for non-USA) and `city` (1 missing), all columns are complete
2. **Geographic Consistency:** All records have valid lat/lon coordinates
3. **Snapshot Data:** All records checked within ~150 minutes of each other
4. **No Time Series:** This is cross-sectional data from a single point in time
5. **Redundant Fields:** `is_broken`, `is_active`, and `dot` appear correlated/derived
6. **High Cardinality:** Street (16,606) and city (6,697) have very high unique values

---

## Recommendations for Modeling

1. **Drop `alt`** - Constant value provides no information
2. **Drop `street`** - Too sparse; use `city` or coordinates instead
3. **Handle Class Imbalance** - Use SMOTE, class weights, or threshold tuning (11% positive class)
4. **Encode Categoricals** - One-hot encode `country`, `state`, `dot`; target encode or cluster `city`
5. **Create Location Features** - Cluster coordinates, create distance features
6. **Validate Redundancy** - Verify relationship between `is_broken`, `is_active`, and `dot`
7. **Consider Country Patterns** - Train separate models per country or add country interactions

---
Generated: 2026-06-01 16:05:28
