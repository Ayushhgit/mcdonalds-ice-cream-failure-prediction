import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, auc
)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import joblib
warnings.filterwarnings('ignore')

print("PHASE 5: MODEL TRAINING & EVALUATION")
print("=" * 80)

# Load engineered features
X = pd.read_csv('dataset/X_engineered.csv')
y = pd.read_csv('dataset/y_engineered.csv')['is_broken'].astype(int)

# Convert all to numeric
X = X.apply(pd.to_numeric, errors='coerce')

print(f"\nDataset loaded:")
print(f"  - Features: {X.shape[1]}")
print(f"  - Samples: {X.shape[0]:,}")
print(f"  - Class distribution: {(y==0).sum():,} (0), {(y==1).sum():,} (1)")

# Fill any remaining missing values
X = X.fillna(X.mean(numeric_only=True))
print(f"✓ Filled missing values")

# Train-test split (stratified, 80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain-test split (80-20 stratified):")
print(f"  - Train: {X_train.shape[0]:,} samples ({(y_train==1).sum():,} positive)")
print(f"  - Test: {X_test.shape[0]:,} samples ({(y_test==1).sum():,} positive)")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print(f"✓ Scaled features using StandardScaler")

# Store for later use
joblib.dump(scaler, 'models/scaler.pkl')

print("\n" + "=" * 80)
print("MODEL 1: LOGISTIC REGRESSION (BASELINE)")
print("=" * 80)

lr_model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    class_weight='balanced',  # Handle class imbalance
    solver='lbfgs'
)

lr_model.fit(X_train_scaled, y_train)
y_pred_lr = lr_model.predict(X_test_scaled)
y_pred_proba_lr = lr_model.predict_proba(X_test_scaled)[:, 1]

lr_metrics = {
    'Accuracy': accuracy_score(y_test, y_pred_lr),
    'Precision': precision_score(y_test, y_pred_lr, zero_division=0),
    'Recall': recall_score(y_test, y_pred_lr, zero_division=0),
    'F1-Score': f1_score(y_test, y_pred_lr, zero_division=0),
    'ROC-AUC': roc_auc_score(y_test, y_pred_proba_lr)
}

print("\nPerformance Metrics:")
for metric, value in lr_metrics.items():
    print(f"  {metric:15}: {value:.4f}")

# Cross-validation
cv_scores = cross_val_score(lr_model, X_train_scaled, y_train, cv=5, scoring='f1')
print(f"\n5-Fold CV F1-Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

joblib.dump(lr_model, 'models/logistic_regression.pkl')
print("✓ Model saved: models/logistic_regression.pkl")

print("\n" + "=" * 80)
print("MODEL 2: RANDOM FOREST")
print("=" * 80)

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    class_weight='balanced',
    n_jobs=-1
)

rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)
y_pred_proba_rf = rf_model.predict_proba(X_test)[:, 1]

rf_metrics = {
    'Accuracy': accuracy_score(y_test, y_pred_rf),
    'Precision': precision_score(y_test, y_pred_rf, zero_division=0),
    'Recall': recall_score(y_test, y_pred_rf, zero_division=0),
    'F1-Score': f1_score(y_test, y_pred_rf, zero_division=0),
    'ROC-AUC': roc_auc_score(y_test, y_pred_proba_rf)
}

print("\nPerformance Metrics:")
for metric, value in rf_metrics.items():
    print(f"  {metric:15}: {value:.4f}")

# Cross-validation
cv_scores = cross_val_score(rf_model, X_train, y_train, cv=5, scoring='f1', n_jobs=-1)
print(f"\n5-Fold CV F1-Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

joblib.dump(rf_model, 'models/random_forest.pkl')
print("✓ Model saved: models/random_forest.pkl")

print("\n" + "=" * 80)
print("MODEL 3: XGBOOST")
print("=" * 80)

xgb_model = XGBClassifier(
    n_estimators=100,
    max_depth=7,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    scale_pos_weight=(len(y_train) - (y_train==1).sum()) / (y_train==1).sum(),  # Handle imbalance
    use_label_encoder=False,
    eval_metric='logloss',
    n_jobs=-1
)

xgb_model.fit(X_train, y_train)
y_pred_xgb = xgb_model.predict(X_test)
y_pred_proba_xgb = xgb_model.predict_proba(X_test)[:, 1]

xgb_metrics = {
    'Accuracy': accuracy_score(y_test, y_pred_xgb),
    'Precision': precision_score(y_test, y_pred_xgb, zero_division=0),
    'Recall': recall_score(y_test, y_pred_xgb, zero_division=0),
    'F1-Score': f1_score(y_test, y_pred_xgb, zero_division=0),
    'ROC-AUC': roc_auc_score(y_test, y_pred_proba_xgb)
}

print("\nPerformance Metrics:")
for metric, value in xgb_metrics.items():
    print(f"  {metric:15}: {value:.4f}")

# Cross-validation
cv_scores = cross_val_score(xgb_model, X_train, y_train, cv=5, scoring='f1', n_jobs=-1)
print(f"\n5-Fold CV F1-Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

joblib.dump(xgb_model, 'models/xgboost.pkl')
print("✓ Model saved: models/xgboost.pkl")

print("\n" + "=" * 80)
print("MODEL COMPARISON")
print("=" * 80)

comparison_df = pd.DataFrame({
    'Logistic Regression': lr_metrics,
    'Random Forest': rf_metrics,
    'XGBoost': xgb_metrics
})

print("\n" + comparison_df.to_string())

# Save comparison
comparison_df.T.to_csv('reports/model_comparison.csv')
print("\n✓ Comparison saved: reports/model_comparison.csv")

# Best model determination
best_model_name = comparison_df.loc['F1-Score'].idxmax()
print(f"\n*** BEST MODEL (by F1-Score): {best_model_name} ***")

# Visualize comparison
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']

for idx, metric in enumerate(metrics_to_plot):
    ax = axes[idx // 3, idx % 3]
    values = comparison_df.loc[metric].values
    colors = ['#3498db', '#2ecc71', '#e74c3c']
    bars = ax.bar(comparison_df.columns, values, color=colors, alpha=0.8, edgecolor='black')
    ax.set_ylabel(metric, fontweight='bold')
    ax.set_ylim([0, 1])
    ax.set_xticklabels(comparison_df.columns, rotation=45, ha='right')
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{height:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=9)

# Hide last subplot
axes[1, 2].axis('off')

plt.suptitle('Model Performance Comparison', fontsize=14, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('reports/figures/11_model_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Visualization saved: reports/figures/11_model_comparison.png")

# Confusion matrices
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

models_data = [
    (y_pred_lr, 'Logistic Regression'),
    (y_pred_rf, 'Random Forest'),
    (y_pred_xgb, 'XGBoost')
]

for idx, (y_pred, model_name) in enumerate(models_data):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                xticklabels=['Working', 'Broken'], yticklabels=['Working', 'Broken'],
                cbar=False, annot_kws={'fontsize': 12, 'fontweight': 'bold'})
    axes[idx].set_title(f'{model_name}\n(Acc: {accuracy_score(y_test, y_pred):.4f})', 
                       fontweight='bold', fontsize=11)
    axes[idx].set_ylabel('True Label', fontweight='bold')
    axes[idx].set_xlabel('Predicted Label', fontweight='bold')

plt.suptitle('Confusion Matrices', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('reports/figures/12_confusion_matrices.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Visualization saved: reports/figures/12_confusion_matrices.png")

# ROC Curves
fig, ax = plt.subplots(figsize=(10, 8))

fpr_lr, tpr_lr, _ = roc_curve(y_test, y_pred_proba_lr)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_pred_proba_rf)
fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_pred_proba_xgb)

ax.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC={roc_auc_score(y_test, y_pred_proba_lr):.4f})', 
        linewidth=2, color='#3498db')
ax.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC={roc_auc_score(y_test, y_pred_proba_rf):.4f})', 
        linewidth=2, color='#2ecc71')
ax.plot(fpr_xgb, tpr_xgb, label=f'XGBoost (AUC={roc_auc_score(y_test, y_pred_proba_xgb):.4f})', 
        linewidth=2, color='#e74c3c')
ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')

ax.set_xlabel('False Positive Rate', fontweight='bold', fontsize=11)
ax.set_ylabel('True Positive Rate', fontweight='bold', fontsize=11)
ax.set_title('ROC Curves - Model Comparison', fontweight='bold', fontsize=12)
ax.legend(loc='lower right', fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1])

plt.tight_layout()
plt.savefig('reports/figures/13_roc_curves.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Visualization saved: reports/figures/13_roc_curves.png")

# Classification reports
print("\n" + "=" * 80)
print("DETAILED CLASSIFICATION REPORTS")
print("=" * 80)

print("\nLogistic Regression:")
print(classification_report(y_test, y_pred_lr, target_names=['Working', 'Broken']))

print("\nRandom Forest:")
print(classification_report(y_test, y_pred_rf, target_names=['Working', 'Broken']))

print("\nXGBoost:")
print(classification_report(y_test, y_pred_xgb, target_names=['Working', 'Broken']))

# Feature importance for tree models
print("\n" + "=" * 80)
print("FEATURE IMPORTANCE")
print("=" * 80)

# Random Forest importance
rf_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nRandom Forest - Top 15 Features:")
print(rf_importance.head(15).to_string(index=False))

# XGBoost importance
xgb_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': xgb_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nXGBoost - Top 15 Features:")
print(xgb_importance.head(15).to_string(index=False))

# Save feature importance
rf_importance.to_csv('reports/feature_importance_rf.csv', index=False)
xgb_importance.to_csv('reports/feature_importance_xgb.csv', index=False)
print("\n✓ Feature importance saved")

# Plot feature importance
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

top_n = 15

# Random Forest
ax = axes[0]
top_rf = rf_importance.head(top_n)
ax.barh(range(len(top_rf)), top_rf['importance'].values, color='#2ecc71', alpha=0.8, edgecolor='black')
ax.set_yticks(range(len(top_rf)))
ax.set_yticklabels(top_rf['feature'].values)
ax.set_xlabel('Importance', fontweight='bold')
ax.set_title(f'Random Forest - Top {top_n} Features', fontweight='bold', fontsize=12)
ax.invert_yaxis()
for i, v in enumerate(top_rf['importance'].values):
    ax.text(v + 0.001, i, f'{v:.4f}', va='center', fontweight='bold', fontsize=9)

# XGBoost
ax = axes[1]
top_xgb = xgb_importance.head(top_n)
ax.barh(range(len(top_xgb)), top_xgb['importance'].values, color='#e74c3c', alpha=0.8, edgecolor='black')
ax.set_yticks(range(len(top_xgb)))
ax.set_yticklabels(top_xgb['feature'].values)
ax.set_xlabel('Importance', fontweight='bold')
ax.set_title(f'XGBoost - Top {top_n} Features', fontweight='bold', fontsize=12)
ax.invert_yaxis()
for i, v in enumerate(top_xgb['importance'].values):
    ax.text(v + 0.01, i, f'{v:.4f}', va='center', fontweight='bold', fontsize=9)

plt.tight_layout()
plt.savefig('reports/figures/14_feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Visualization saved: reports/figures/14_feature_importance.png")

print("\n" + "=" * 80)
print("MODELING COMPLETE!")
print("=" * 80)
print(f"\nBest Model: {best_model_name}")
print(f"  - Accuracy: {comparison_df.loc['Accuracy', best_model_name]:.4f}")
print(f"  - F1-Score: {comparison_df.loc['F1-Score', best_model_name]:.4f}")
print(f"  - ROC-AUC: {comparison_df.loc['ROC-AUC', best_model_name]:.4f}")
