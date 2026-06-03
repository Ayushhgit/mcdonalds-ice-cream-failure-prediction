# Machine Learning Problem Definition

## Executive Summary

**Project Name:** McPredict - McDonald's Ice Cream Machine Breakdown Predictor

**Objective:** Predict whether a McDonald's ice cream machine is currently broken based on its geographic location and operational status.

**Problem Type:** Binary Classification (Broken vs. Working)

---

## Business Context

### Background
McDonald's ice cream machines are notorious for breaking down frequently, impacting customer satisfaction and revenue. Having a system that can identify which locations are likely to have machine issues can help with:
- Preventive maintenance scheduling
- Resource allocation for technician dispatches
- Customer expectation management
- Inventory planning

### Current State
- **Total Machines:** 16,671 McDonald's locations worldwide
- **Broken Machines:** 1,857 (11.14%)
- **Working Machines:** 14,814 (88.86%)

---

## Problem Statement

### Primary Prediction Task
**Predict whether a McDonald's ice cream machine is broken, given its geographic location and related features.**

### Target Variable
- **Name:** `is_broken`
- **Type:** Binary (Boolean)
- **Values:** 
  - `True` = Machine is currently broken/non-functional
  - `False` = Machine is currently working
- **Class Distribution:**
  - Class 0 (Working): 14,814 (88.86%) - Majority class
  - Class 1 (Broken): 1,857 (11.14%) - Minority class
- **Imbalance Ratio:** ~8:1 (working:broken)

### Target Domain
- McDonald's locations in 4 countries: USA, Canada, UK, Germany
- Geographic span: Latitude (-159.37 to 64.86), Longitude (-159.37 to 14.97)

---

## Available Features

### Feature Set

#### Geographic Coordinates (Continuous)
- `lat` (Latitude): Precise location coordinate
- `lon` (Longitude): Precise location coordinate

#### Administrative Location (Categorical)
- `country`: USA, CA (Canada), UK, DE (Germany)
- `state`: US state code (for USA locations only; 52 unique values)
- `city`: City name (6,697 unique values)

#### Operational Status (Categorical/Boolean)
- `is_active`: Whether the location is open/active
- `dot`: Derived status field (working/broken/inactive)

#### Temporal Reference (Metadata)
- `last_checked`: Time when status was checked (~150 minutes before data collection)

### Excluded Features (No Predictive Value)
- `alt` (Altitude): Constant value of 0 for all records
- `street` (Address): Too sparse (16,606 unique for 16,671 records); location already captured by lat/lon/city

---

## Data Characteristics

### Type
- **Cross-Sectional Data:** Single snapshot in time (~150 minutes ago)
- **Not Time-Series:** No historical data; cannot model temporal trends
- **Not Longitudinal:** No tracking of individual machines over time

### Coverage
- **Geographic:** 4 countries, primarily USA (76.3%)
- **Temporal:** Single point in time with ~10-minute collection window

### Data Quality
- **Completeness:** >99% (only `state` missing for non-USA locations)
- **Validity:** All lat/lon values valid and consistent

---

## Modeling Approach

### Strategy: Geographic-Based Classification

Since we have a cross-sectional dataset without time-series data, the approach will focus on:

1. **Geographic Patterns:** Different regions may have different breakdown rates
2. **Location-Based Clustering:** Machines in similar areas may have similar failure patterns
3. **Country/State Effects:** Regional infrastructure differences may affect breakdown rates
4. **Spatial Features:** Distance-based features, location clusters, etc.

### Why Geographic Patterns?

The dataset shows:
- **Geographic Variation:** Breakdown rates likely differ by country/region
- **Spatial Autocorrelation:** Nearby machines may have similar issues
- **Infrastructure Differences:** USA vs. UK vs. Germany may have different machine specifications/maintenance standards

### Feature Engineering Plan

#### 1. Location Encoding
- Keep `lat` and `lon` as-is for distance calculations
- Create location clusters (K-means on lat/lon)
- Calculate distance to cluster centers

#### 2. Geographic Features
- Country encoding (one-hot or ordinal)
- State encoding for USA locations
- City-level aggregates (mean breakdown rate by city)

#### 3. Spatial Features
- Distance to nearest other broken machine
- Density of broken machines in radius
- Local breakdown rate (% broken in geographic vicinity)

#### 4. Regional Aggregates
- Breakdown rate by country
- Breakdown rate by state/region
- Breakdown rate by city cluster

---

## Modeling Objectives

### Primary Goal
Build an accurate classifier that predicts machine breakdown status based on available features.

### Success Criteria
Develop a model that:
1. Achieves >75% recall on broken machines (minimize false negatives - miss broken machines)
2. Maintains reasonable precision (avoid too many false alarms)
3. Generalizes across all 4 countries
4. Provides interpretable predictions (explainable via SHAP)

### Secondary Goals
1. Compare multiple algorithms (Logistic Regression, Random Forest, XGBoost)
2. Provide feature importance rankings
3. Generate country-specific insights
4. Enable individual prediction explanations

---

## Evaluation Strategy

### Metrics (in priority order)

1. **Recall** (True Positive Rate)
   - Why: Minimize missed broken machines that could disappoint customers
   - Target: >75% recall on broken class
   - Formula: TP / (TP + FN)

2. **Precision** (Positive Predictive Value)
   - Why: Avoid wasteful technician dispatches
   - Target: >50% precision minimum
   - Formula: TP / (TP + FP)

3. **F1-Score**
   - Why: Balance between recall and precision
   - Formula: 2 × (Precision × Recall) / (Precision + Recall)

4. **ROC-AUC**
   - Why: Evaluate performance across all classification thresholds
   - Target: >0.80 AUC

5. **Accuracy**
   - Why: Overall correctness (secondary due to class imbalance)
   - Note: Can be misleading with imbalanced data

### Evaluation Method
- Train/test split: 80/20 stratified
- Cross-validation: 5-fold stratified CV for stability assessment
- Threshold tuning: Find optimal threshold given recall/precision tradeoff

### Class Imbalance Handling
Given 11% positive class:
- Use stratified splits
- Apply class weights in models
- Consider SMOTE or other resampling
- Use ROC-AUC and F1 instead of accuracy

---

## Data Limitations & Assumptions

### Limitations
1. **No Historical Data:** Cannot predict future breakdowns; only classify current status
2. **No Maintenance History:** Don't know when machines were last serviced
3. **No Usage/Load Data:** Don't know how much each machine is used
4. **Snapshot Only:** Single point in time; cannot model trends
5. **Missing Temporal Context:** Don't know how long machines have been in current state

### Assumptions
1. **Geographic Patterns Exist:** Breakdown rates vary meaningfully by location
2. **Spatial Autocorrelation:** Nearby machines have similar breakdown patterns
3. **Stationarity:** Current patterns are representative of future patterns
4. **Causation from Geography:** Location features causally affect breakdown probability

---

## Deployment Considerations

### Use Cases
1. **Preventive Dispatch:** Route technicians to high-probability broken locations
2. **Maintenance Planning:** Schedule preventive maintenance in high-risk regions
3. **Inventory Management:** Stock spare parts based on regional predictions
4. **Customer Management:** Set customer expectations for availability

### Model Serving
- **Batch Predictions:** Daily/weekly predictions for all locations
- **Real-time Predictions:** API for single-location predictions
- **Monitoring:** Track prediction accuracy and model drift over time

### Retraining Schedule
- **Trigger:** When accuracy drops below 70% or after 1 month
- **Frequency:** Retrain on new data as it accumulates
- **Validation:** Always evaluate on hold-out test set

---

## Success Metrics (Business)

1. **Recall on Broken Machines:** >75% - Catch most broken machines
2. **Model Accuracy:** >85% - Overall correct predictions
3. **Geographic Coverage:** Works across all 4 countries
4. **Interpretability:** Can explain why a machine predicted as broken
5. **Latency:** Predictions within <100ms for real-time use cases

---

## Timeline & Deliverables

### Phase 1: Dataset Analysis [COMPLETE]
- [DONE] Inspect dataset structure
- [DONE] Generate summary reports
- [DONE] Create data dictionary

### Phase 2: Exploratory Data Analysis
- [ ] Generate visualizations
- [ ] Analyze geographic patterns
- [ ] Identify potential features

### Phase 3: Feature Engineering
- [ ] Create location clusters
- [ ] Generate spatial features
- [ ] Aggregate by region

### Phase 4: Modeling
- [ ] Train baseline models
- [ ] Hyperparameter tuning
- [ ] Model comparison

### Phase 5: Explainability
- [ ] SHAP analysis
- [ ] Feature importance
- [ ] Decision explanations

### Phase 6: Deployment
- [ ] Streamlit dashboard
- [ ] FastAPI backend
- [ ] MLflow tracking

---

## Conclusion

McPredict aims to predict McDonald's ice cream machine failures using geographic and location-based features. The key insight is that machine breakdown patterns are likely strongly influenced by location (country, region, local infrastructure). By building a location-aware classifier, we can identify high-risk locations and enable proactive maintenance and customer service improvements.

The challenge is the imbalanced dataset (11% broken), which requires careful evaluation metric selection and model training strategies. The reward is actionable predictions that can directly improve McDonald's operations and customer experience.

---
Generated: 2026-06-01 16:15:42
