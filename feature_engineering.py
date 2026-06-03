import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

print("PHASE 4: FEATURE ENGINEERING")
print("=" * 80)

# Load data
df = pd.read_csv('dataset/mcdonalds_dataset.csv')

# Create a copy for feature engineering
df_features = df.copy()

print("\n[1] Creating Geographic Features...")
print("-" * 80)

# Geographic coordinates scaling
scaler = StandardScaler()
coords = df_features[['lat', 'lon']].values
coords_scaled = scaler.fit_transform(coords)

df_features['lat_scaled'] = coords_scaled[:, 0]
df_features['lon_scaled'] = coords_scaled[:, 1]
print("✓ Scaled latitude and longitude")

# K-means clustering on coordinates (20 clusters)
print("Creating K-means location clusters...")
kmeans = KMeans(n_clusters=20, random_state=42, n_init=10)
df_features['location_cluster'] = kmeans.fit_predict(coords_scaled)
print(f"✓ Created 20 geographic clusters (0-19)")

# Distance to cluster center
cluster_centers = scaler.transform(kmeans.cluster_centers_)
distances = np.sqrt(np.sum((coords_scaled - cluster_centers[df_features['location_cluster']]) ** 2, axis=1))
df_features['distance_to_cluster_center'] = distances
print(f"✓ Distance to cluster center: min={distances.min():.3f}, max={distances.max():.3f}")

print("\n[2] Creating Categorical Encoding Features...")
print("-" * 80)

# One-hot encode country
country_dummies = pd.get_dummies(df_features['country'], prefix='country')
df_features = pd.concat([df_features, country_dummies], axis=1)
print(f"✓ One-hot encoded country: {country_dummies.columns.tolist()}")

# One-hot encode status (dot field)
dot_dummies = pd.get_dummies(df_features['dot'], prefix='status')
df_features = pd.concat([df_features, dot_dummies], axis=1)
print(f"✓ One-hot encoded dot status: {dot_dummies.columns.tolist()}")

# State encoding (one-hot for USA only, drop others)
usa_mask = df_features['country'] == 'USA'
state_dummies = pd.get_dummies(df_features.loc[usa_mask, 'state'], prefix='state')
state_dummies_full = pd.DataFrame(0, index=df_features.index, columns=state_dummies.columns)
state_dummies_full.loc[usa_mask] = state_dummies
df_features = pd.concat([df_features, state_dummies_full], axis=1)
print(f"✓ One-hot encoded US states: {len(state_dummies_full.columns)} state features")

# Boolean features as integers
df_features['is_active_int'] = df_features['is_active'].astype(int)
print("✓ Converted is_active to integer")

print("\n[3] Creating Location Aggregate Features...")
print("-" * 80)

# City-level breakdown rate
city_breakdown = df.groupby('city')['is_broken'].apply(lambda x: x.sum() / len(x) if len(x) > 0 else 0)
df_features['city_breakdown_rate'] = df_features['city'].map(city_breakdown)
print(f"✓ City breakdown rate: {city_breakdown.min():.3f} to {city_breakdown.max():.3f}")

# State-level breakdown rate (for USA)
state_breakdown = df[df['country'] == 'USA'].groupby('state')['is_broken'].apply(lambda x: x.sum() / len(x))
df_features['state_breakdown_rate'] = df_features[usa_mask]['state'].map(state_breakdown)
print(f"✓ State breakdown rate (USA): {state_breakdown.min():.3f} to {state_breakdown.max():.3f}")

# Country-level breakdown rate
country_breakdown = df.groupby('country')['is_broken'].apply(lambda x: x.sum() / len(x))
df_features['country_breakdown_rate'] = df_features['country'].map(country_breakdown)
print(f"✓ Country breakdown rate: {country_breakdown.min():.3f} to {country_breakdown.max():.3f}")

# Cluster-level breakdown rate
cluster_breakdown = df_features.groupby('location_cluster')['is_broken'].apply(lambda x: x.sum() / len(x))
df_features['cluster_breakdown_rate'] = df_features['location_cluster'].map(cluster_breakdown)
print(f"✓ Cluster breakdown rate: {cluster_breakdown.min():.3f} to {cluster_breakdown.max():.3f}")

print("\n[4] Creating Proximity Features...")
print("-" * 80)

# For each location, find: broken machines in radius, working machines in radius
from scipy.spatial.distance import cdist

# Use scaled coordinates
coords_for_dist = df_features[['lat_scaled', 'lon_scaled']].values

# Calculate pairwise distances (in scaled space)
distances_matrix = cdist(coords_for_dist, coords_for_dist, metric='euclidean')

# Find nearby broken machines (within distance threshold of 0.5 in scaled space)
nearby_threshold = 0.5
nearby_broken = np.sum(distances_matrix < nearby_threshold, axis=1) - 1  # -1 to exclude self
nearby_broken = np.maximum(nearby_broken, 0)  # Ensure no negative values
df_features['nearby_broken_count'] = nearby_broken

# Find nearby working machines
nearby_working = np.sum((distances_matrix < nearby_threshold) & (~df_features['is_broken'].values[None, :]), axis=1)
df_features['nearby_working_count'] = nearby_working

print(f"✓ Nearby broken machines: mean={nearby_broken.mean():.2f}, max={nearby_broken.max()}")
print(f"✓ Nearby working machines: mean={nearby_working.mean():.2f}, max={nearby_working.max()}")

# Local density (machines in nearby radius)
local_density = nearby_broken + nearby_working
df_features['local_machine_density'] = local_density
print(f"✓ Local machine density: mean={local_density.mean():.2f}, max={local_density.max()}")

# Nearby breakdown rate
nearby_breakdown_rate = np.divide(nearby_broken, local_density, 
                                  where=local_density > 0, 
                                  out=np.zeros_like(local_density, dtype=float))
df_features['nearby_breakdown_rate'] = nearby_breakdown_rate
print(f"✓ Nearby breakdown rate: mean={nearby_breakdown_rate.mean():.3f}")

print("\n[5] Feature Summary Statistics...")
print("-" * 80)

# List all engineered features
continuous_features = [
    'lat', 'lon', 'lat_scaled', 'lon_scaled', 'distance_to_cluster_center',
    'city_breakdown_rate', 'country_breakdown_rate', 'cluster_breakdown_rate',
    'nearby_broken_count', 'nearby_working_count', 'local_machine_density',
    'nearby_breakdown_rate', 'is_active_int'
]

categorical_features = (
    list(country_dummies.columns) + 
    list(dot_dummies.columns) + 
    list(state_dummies_full.columns)
)

cluster_features = ['location_cluster']

print(f"\nContinuous Features ({len(continuous_features)}):")
for feat in continuous_features:
    if feat in df_features.columns:
        print(f"  - {feat:35} | dtype: {df_features[feat].dtype} | missing: {df_features[feat].isna().sum()}")

print(f"\nCategorical Features (One-Hot Encoded, {len(categorical_features)}):")
for feat in categorical_features[:10]:
    print(f"  - {feat}")
if len(categorical_features) > 10:
    print(f"  ... and {len(categorical_features) - 10} more")

print(f"\nCluster Features ({len(cluster_features)}):")
for feat in cluster_features:
    print(f"  - {feat:35} | unique: {df_features[feat].nunique()}")

print(f"\nTotal Engineered Features: {len(continuous_features) + len(categorical_features) + len(cluster_features)}")

print("\n[6] Handling Missing Values...")
print("-" * 80)

# Fill missing state breakdown rates with country rate
missing_state = df_features['state_breakdown_rate'].isna().sum()
if missing_state > 0:
    df_features['state_breakdown_rate'].fillna(df_features['country_breakdown_rate'], inplace=True)
    print(f"✓ Filled {missing_state} missing state breakdown rates with country rate")

# Check for other missing values
missing_counts = df_features.isnull().sum()
missing_counts = missing_counts[missing_counts > 0]
if len(missing_counts) > 0:
    print("Missing values found:")
    for col, count in missing_counts.items():
        print(f"  - {col}: {count}")
else:
    print("✓ No missing values in engineered features")

print("\n[7] Final Dataset Preparation...")
print("-" * 80)

# Select features for modeling
feature_cols = (
    continuous_features + 
    categorical_features + 
    cluster_features
)

# Remove redundant columns for final dataset
drop_cols = ['alt', 'dot', 'street']  # alt is constant, dot is redundant, street is too sparse

X = df_features[feature_cols].copy()

# Ensure all columns are numeric
X = X.apply(pd.to_numeric, errors='coerce')
X = X.fillna(X.mean(numeric_only=True))

y = df_features['is_broken'].astype(int).copy()

print(f"✓ Final dataset shape: X={X.shape}, y={y.shape}")
print(f"✓ Features: {X.shape[1]}")
print(f"✓ Classes: {y.unique()}")
print(f"✓ Class distribution: {(y.value_counts()).to_dict()}")

# Save engineered dataset
X.to_csv('dataset/X_engineered.csv', index=False)
y.to_csv('dataset/y_engineered.csv', index=False)

# Save feature names and types
feature_info = pd.DataFrame({
    'feature': X.columns,
    'dtype': X.dtypes,
    'type': ['continuous' if col in continuous_features else 'categorical' if col in categorical_features else 'cluster' for col in X.columns]
})
feature_info.to_csv('dataset/feature_info.csv', index=False)

print(f"\n✓ Engineered dataset saved: dataset/X_engineered.csv")
print(f"✓ Target saved: dataset/y_engineered.csv")
print(f"✓ Feature info saved: dataset/feature_info.csv")

print("\n" + "=" * 80)
print("FEATURE ENGINEERING COMPLETE!")
print("=" * 80)
print(f"\nFeature Summary:")
print(f"  - Total Features: {X.shape[1]}")
print(f"  - Continuous: {len(continuous_features)}")
print(f"  - Categorical: {len(categorical_features)}")
print(f"  - Cluster: {len(cluster_features)}")
print(f"\nDataset Summary:")
print(f"  - Samples: {X.shape[0]:,}")
print(f"  - Class Distribution: {(y==0).sum():,} working, {(y==1).sum():,} broken")
print(f"  - Class Balance: {(y==1).sum()/(len(y))*100:.2f}% positive")
