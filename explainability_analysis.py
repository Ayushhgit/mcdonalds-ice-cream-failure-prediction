import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

print("PHASE 6: EXPLAINABILITY ANALYSIS")
print("=" * 80)

# Load data
X = pd.read_csv('dataset/X_engineered.csv')
y = pd.read_csv('dataset/y_engineered.csv')['is_broken'].astype(int)
X = X.apply(pd.to_numeric, errors='coerce').fillna(X.mean(numeric_only=True))

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Load models
rf_model = joblib.load('models/random_forest.pkl')
xgb_model = joblib.load('models/xgboost.pkl')

print(f"\nModels loaded.")
print(f"Analysis using test set: {len(X_test):,} samples")

# ===== PERMUTATION IMPORTANCE =====
print("\n" + "=" * 80)
print("PERMUTATION IMPORTANCE ANALYSIS")
print("=" * 80)

from sklearn.inspection import permutation_importance

print("\nCalculating permutation importance for Random Forest...")
rf_perm = permutation_importance(rf_model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)
rf_perm_df = pd.DataFrame({
    'feature': X_test.columns,
    'importance': rf_perm['importances_mean'],
    'std': rf_perm['importances_std']
}).sort_values('importance', ascending=False)

print("✓ Top 15 features by Permutation Importance (Random Forest):")
print(rf_perm_df.head(15).to_string(index=False))

print("\nCalculating permutation importance for XGBoost...")
xgb_perm = permutation_importance(xgb_model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)
xgb_perm_df = pd.DataFrame({
    'feature': X_test.columns,
    'importance': xgb_perm['importances_mean'],
    'std': xgb_perm['importances_std']
}).sort_values('importance', ascending=False)

print("✓ Top 15 features by Permutation Importance (XGBoost):")
print(xgb_perm_df.head(15).to_string(index=False))

# ===== PERMUTATION IMPORTANCE VISUALIZATION =====
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# Random Forest
rf_top = rf_perm_df.head(15)
axes[0].barh(range(len(rf_top)), rf_top['importance'].values, 
            xerr=rf_top['std'].values, color='#2ecc71', alpha=0.8, edgecolor='black', capsize=5)
axes[0].set_yticks(range(len(rf_top)))
axes[0].set_yticklabels(rf_top['feature'].values)
axes[0].set_xlabel('Permutation Importance', fontweight='bold')
axes[0].set_title('Random Forest - Top 15 Features by Permutation Importance', fontweight='bold', fontsize=12)
axes[0].invert_yaxis()
for i, v in enumerate(rf_top['importance'].values):
    axes[0].text(v + 0.001, i, f'{v:.5f}', va='center', fontweight='bold', fontsize=9)

# XGBoost
xgb_top = xgb_perm_df.head(15)
axes[1].barh(range(len(xgb_top)), xgb_top['importance'].values, 
            xerr=xgb_top['std'].values, color='#e74c3c', alpha=0.8, edgecolor='black', capsize=5)
axes[1].set_yticks(range(len(xgb_top)))
axes[1].set_yticklabels(xgb_top['feature'].values)
axes[1].set_xlabel('Permutation Importance', fontweight='bold')
axes[1].set_title('XGBoost - Top 15 Features by Permutation Importance', fontweight='bold', fontsize=12)
axes[1].invert_yaxis()
for i, v in enumerate(xgb_top['importance'].values):
    axes[1].text(v + 0.001, i, f'{v:.5f}', va='center', fontweight='bold', fontsize=9)

plt.suptitle('Permutation Importance Analysis', fontweight='bold', fontsize=13)
plt.tight_layout()
plt.savefig('reports/figures/15_permutation_importance.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: reports/figures/15_permutation_importance.png")

# ===== PARTIAL DEPENDENCE PLOTS =====
print("\n" + "=" * 80)
print("PARTIAL DEPENDENCE ANALYSIS")
print("=" * 80)

from sklearn.inspection import partial_dependence

# Get top 4 most important features
top_features_idx = np.argsort(rf_model.feature_importances_)[-4:]
top_features = [X_test.columns[i] for i in top_features_idx]

print(f"\nGenerating partial dependence plots for top 4 features...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for idx, feat_idx in enumerate(top_features_idx):
    pd_result = partial_dependence(rf_model, X_test, [feat_idx])
    ax = axes[idx]
    
    ax.plot(pd_result['grid_values'][0], pd_result['average'][0], 
            color='#2ecc71', linewidth=2.5, marker='o', markersize=6)
    ax.fill_between(pd_result['grid_values'][0], pd_result['average'][0], alpha=0.2, color='#2ecc71')
    ax.set_xlabel(X_test.columns[feat_idx], fontweight='bold')
    ax.set_ylabel('Prediction Value', fontweight='bold')
    ax.set_title(f'Partial Dependence: {X_test.columns[feat_idx]}', fontweight='bold', fontsize=11)
    ax.grid(True, alpha=0.3)

plt.suptitle('Random Forest - Partial Dependence Plots', fontweight='bold', fontsize=12)
plt.tight_layout()
plt.savefig('reports/figures/16_partial_dependence.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: reports/figures/16_partial_dependence.png")

# ===== PREDICTION CONFIDENCE ANALYSIS =====
print("\n" + "=" * 80)
print("PREDICTION CONFIDENCE ANALYSIS")
print("=" * 80)

rf_proba = rf_model.predict_proba(X_test)
xgb_proba = xgb_model.predict_proba(X_test)

# Get maximum probability (confidence)
rf_confidence = rf_proba.max(axis=1)
xgb_confidence = xgb_proba.max(axis=1)

# Plot confidence distributions
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(rf_confidence, bins=30, color='#2ecc71', alpha=0.7, edgecolor='black')
axes[0].set_xlabel('Prediction Confidence', fontweight='bold')
axes[0].set_ylabel('Frequency', fontweight='bold')
axes[0].set_title(f'Random Forest - Prediction Confidence Distribution\n(Mean: {rf_confidence.mean():.4f})', 
                 fontweight='bold', fontsize=11)
axes[0].axvline(rf_confidence.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {rf_confidence.mean():.4f}')
axes[0].legend()

axes[1].hist(xgb_confidence, bins=30, color='#e74c3c', alpha=0.7, edgecolor='black')
axes[1].set_xlabel('Prediction Confidence', fontweight='bold')
axes[1].set_ylabel('Frequency', fontweight='bold')
axes[1].set_title(f'XGBoost - Prediction Confidence Distribution\n(Mean: {xgb_confidence.mean():.4f})', 
                 fontweight='bold', fontsize=11)
axes[1].axvline(xgb_confidence.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {xgb_confidence.mean():.4f}')
axes[1].legend()

plt.suptitle('Model Confidence Analysis', fontweight='bold', fontsize=12)
plt.tight_layout()
plt.savefig('reports/figures/17_confidence_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Saved: reports/figures/17_confidence_distribution.png")

# ===== PREDICTION ANALYSIS BY GEOGRAPHIC REGION =====
print("\nAnalyzing predictions by geographic region...")

# Reload full dataset to get geographic info
df_full = pd.read_csv('dataset/mcdonalds_dataset.csv')
_, X_test_full, _, y_test_full = train_test_split(df_full, df_full['is_broken'].astype(int), 
                                                    test_size=0.2, random_state=42, 
                                                    stratify=df_full['is_broken'].astype(int))

rf_pred_conf = rf_model.predict_proba(X_test)[:, 1]
by_country = pd.DataFrame({
    'country': X_test_full['country'].values,
    'confidence': rf_pred_conf,
    'prediction': rf_model.predict(X_test),
    'actual': y_test_full.values
})

# Calculate accuracy by country
country_analysis = by_country.groupby('country').agg({
    'confidence': ['mean', 'std'],
    'prediction': lambda x: (x == by_country.loc[x.index, 'actual']).mean()
}).round(4)

print("\nPrediction Analysis by Country:")
print(country_analysis)

# ===== SAVE EXPLANATIONS FOR DASHBOARD =====
print("\n" + "=" * 80)
print("SAVING EXPLAINABILITY DATA FOR DASHBOARD")
print("=" * 80)

rf_perm_df.to_csv('reports/permutation_importance_rf.csv', index=False)
xgb_perm_df.to_csv('reports/permutation_importance_xgb.csv', index=False)

# Save model predictions and confidence
predictions_df = pd.DataFrame({
    'y_test': y_test.values,
    'rf_pred': rf_model.predict(X_test),
    'rf_confidence': rf_proba[:, 1],
    'xgb_pred': xgb_model.predict(X_test),
    'xgb_confidence': xgb_proba[:, 1]
})
predictions_df.to_csv('dataset/predictions_test.csv', index=False)

print("✓ Permutation importance saved")
print("✓ Predictions and confidence scores saved")

print("\n" + "=" * 80)
print("EXPLAINABILITY PHASE COMPLETE!")
print("=" * 80)
print(f"\nKey Insights:")
print(f"  - RF Mean Confidence: {rf_confidence.mean():.4f}")
print(f"  - XGB Mean Confidence: {xgb_confidence.mean():.4f}")
print(f"  - Top Feature (RF): {rf_perm_df.iloc[0]['feature']}")
print(f"  - Top Feature (XGB): {xgb_perm_df.iloc[0]['feature']}")
print(f"\nGenerated Visualizations:")
print(f"  ✓ Permutation Importance")
print(f"  ✓ Partial Dependence Plots")
print(f"  ✓ Prediction Confidence Distribution")
