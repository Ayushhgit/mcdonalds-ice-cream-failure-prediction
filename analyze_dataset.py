import pandas as pd
import numpy as np

df = pd.read_csv('dataset/mcdonalds_dataset.csv')

print('=' * 80)
print('CATEGORICAL COLUMNS ANALYSIS')
print('=' * 80)

print()
print('is_broken (TARGET VARIABLE):')
print(df['is_broken'].value_counts())
broken_pct = (df['is_broken'].sum() / len(df) * 100)
print(f'Broken %: {broken_pct:.2f}%')

print()
print('is_active:')
print(df['is_active'].value_counts())

print()
print('dot (likely Day of the Week):')
print(df['dot'].value_counts())

print()
print('country:')
print(df['country'].value_counts())

print()
print('last_checked (sample values):')
print(df['last_checked'].unique()[:10])

print()
print('state (top 20):')
print(df['state'].value_counts().head(20))

print()
print('UNIQUE STORES & GEOGRAPHIC INFO:')
print(f'Total unique street addresses: {df["street"].nunique()}')
print(f'Total unique cities: {df["city"].nunique()}')
print(f'Total unique countries: {df["country"].nunique()}')
print(f'Total locations (rows): {len(df)}')

print()
print('GEOGRAPHIC DISTRIBUTION BY COUNTRY:')
for country in df['country'].unique():
    subset = df[df['country'] == country]
    print(f'  {country}: {len(subset)} stores')
