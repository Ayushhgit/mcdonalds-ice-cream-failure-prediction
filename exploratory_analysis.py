import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set up plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

# Load data
df = pd.read_csv('dataset/mcdonalds_dataset.csv')

# Create figures directory if it doesn't exist
Path('reports/figures').mkdir(parents=True, exist_ok=True)

print("Generating EDA Visualizations...")
print("=" * 80)

# 1. FAILURE DISTRIBUTION
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Count plot
counts = df['is_broken'].value_counts()
colors = ['#2ecc71', '#e74c3c']
axes[0].bar(['Working', 'Broken'], counts.values, color=colors, alpha=0.8, edgecolor='black')
axes[0].set_ylabel('Count', fontsize=12, fontweight='bold')
axes[0].set_title('Machine Status Distribution', fontsize=12, fontweight='bold')
axes[0].set_ylim([0, 16000])
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 200, f'{v:,}\n({v/len(df)*100:.1f}%)', ha='center', fontweight='bold')

# Pie chart
axes[1].pie(counts.values, labels=['Working (88.86%)', 'Broken (11.14%)'], 
            colors=colors, autopct='%1.1f%%', startangle=90, textprops={'fontsize': 11, 'fontweight': 'bold'})
axes[1].set_title('Proportion of Broken Machines', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('reports/figures/01_failure_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ 01_failure_distribution.png")

# 2. STATUS BY COUNTRY
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

country_status = df.groupby(['country', 'is_broken']).size().unstack()
country_pct = df.groupby('country')['is_broken'].apply(lambda x: (x.sum()/len(x)*100))

# Stacked bar
country_status.plot(kind='bar', ax=axes[0], color=['#2ecc71', '#e74c3c'], alpha=0.8, edgecolor='black')
axes[0].set_title('Machine Status by Country', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Count', fontsize=11, fontweight='bold')
axes[0].set_xlabel('Country', fontsize=11, fontweight='bold')
axes[0].legend(['Working', 'Broken'], loc='upper left')
axes[0].tick_params(axis='x', rotation=45)

# Broken percentage by country
country_pct.sort_values(ascending=False).plot(kind='bar', ax=axes[1], color='#e74c3c', alpha=0.8, edgecolor='black')
axes[1].set_title('Breakdown Rate by Country (%)', fontsize=12, fontweight='bold')
axes[1].set_ylabel('% Broken', fontsize=11, fontweight='bold')
axes[1].set_xlabel('Country', fontsize=11, fontweight='bold')
axes[1].tick_params(axis='x', rotation=45)
for i, v in enumerate(country_pct.sort_values(ascending=False).values):
    axes[1].text(i, v + 0.2, f'{v:.2f}%', ha='center', fontweight='bold', fontsize=10)

plt.tight_layout()
plt.savefig('reports/figures/02_status_by_country.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ 02_status_by_country.png")

# 3. STATUS BY ACTIVE/INACTIVE
fig, ax = plt.subplots(figsize=(10, 6))

active_status = df.groupby(['is_active', 'is_broken']).size().unstack()
active_status.plot(kind='bar', ax=ax, color=['#2ecc71', '#e74c3c'], alpha=0.8, edgecolor='black')
ax.set_title('Machine Status by Location Active Status', fontsize=12, fontweight='bold')
ax.set_ylabel('Count', fontsize=11, fontweight='bold')
ax.set_xlabel('Location Active', fontsize=11, fontweight='bold')
ax.set_xticklabels(['Inactive', 'Active'], rotation=0)
ax.legend(['Working', 'Broken'], loc='upper right')
for i, v in enumerate(active_status.values.T):
    ax.text(i-0.2, v[0]/2, f'{v[0]:,}', ha='center', fontweight='bold', color='white')
    ax.text(i+0.2, v[0]+v[1]/2, f'{v[1]:,}', ha='center', fontweight='bold', color='white')

plt.tight_layout()
plt.savefig('reports/figures/03_status_by_active.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ 03_status_by_active.png")

# 4. TOP 20 US STATES - BREAKDOWN RATE
fig, ax = plt.subplots(figsize=(12, 6))

usa_df = df[df['country'] == 'USA']
state_breakdown = usa_df.groupby('state')['is_broken'].apply(lambda x: (x.sum()/len(x)*100))
top_states = state_breakdown.nlargest(20)

bars = ax.barh(range(len(top_states)), top_states.values, color='#e74c3c', alpha=0.8, edgecolor='black')
ax.set_yticks(range(len(top_states)))
ax.set_yticklabels(top_states.index)
ax.set_xlabel('Breakdown Rate (%)', fontsize=11, fontweight='bold')
ax.set_title('Top 20 US States by Machine Breakdown Rate', fontsize=12, fontweight='bold')
ax.invert_yaxis()
for i, v in enumerate(top_states.values):
    ax.text(v + 0.2, i, f'{v:.2f}%', va='center', fontweight='bold', fontsize=9)

plt.tight_layout()
plt.savefig('reports/figures/04_breakdown_by_state.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ 04_breakdown_by_state.png")

# 5. GEOGRAPHIC DISTRIBUTION - SCATTER PLOT
fig, ax = plt.subplots(figsize=(14, 8))

# Color by broken status
colors_map = {False: '#2ecc71', True: '#e74c3c'}
for status in [False, True]:
    mask = df['is_broken'] == status
    label = 'Broken' if status else 'Working'
    ax.scatter(df[mask]['lon'], df[mask]['lat'], 
              c=colors_map[status], label=label, alpha=0.6, s=30, edgecolors='black', linewidth=0.5)

ax.set_xlabel('Longitude', fontsize=11, fontweight='bold')
ax.set_ylabel('Latitude', fontsize=11, fontweight='bold')
ax.set_title('Geographic Distribution of McDonald\'s Machines', fontsize=12, fontweight='bold')
ax.legend(loc='upper right', fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('reports/figures/05_geographic_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ 05_geographic_distribution.png")

# 6. BREAKDOWN RATE BY CITY (TOP 20)
fig, ax = plt.subplots(figsize=(12, 6))

city_breakdown = df.groupby('city').agg({'is_broken': ['sum', 'count']})
city_breakdown.columns = ['broken', 'total']
city_breakdown['rate'] = city_breakdown['broken'] / city_breakdown['total'] * 100
city_breakdown = city_breakdown[city_breakdown['total'] >= 5]  # At least 5 stores
top_cities = city_breakdown.nlargest(20, 'rate')

bars = ax.barh(range(len(top_cities)), top_cities['rate'].values, color='#e74c3c', alpha=0.8, edgecolor='black')
ax.set_yticks(range(len(top_cities)))
ax.set_yticklabels([f"{city} (n={int(row['total'])})" for city, row in top_cities.iterrows()], fontsize=9)
ax.set_xlabel('Breakdown Rate (%)', fontsize=11, fontweight='bold')
ax.set_title('Top 20 Cities by Breakdown Rate (min 5 stores)', fontsize=12, fontweight='bold')
ax.invert_yaxis()
for i, v in enumerate(top_cities['rate'].values):
    ax.text(v + 0.5, i, f'{v:.1f}%', va='center', fontweight='bold', fontsize=9)

plt.tight_layout()
plt.savefig('reports/figures/06_breakdown_by_city.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ 06_breakdown_by_city.png")

# 7. GEOGRAPHIC DENSITY HEATMAP (USA Only)
fig, ax = plt.subplots(figsize=(14, 8))

usa_df = df[df['country'] == 'USA']
h = ax.hexbin(usa_df['lon'], usa_df['lat'], gridsize=30, cmap='YlOrRd', mincnt=1, edgecolors='black', linewidths=0.2)
ax.set_xlabel('Longitude', fontsize=11, fontweight='bold')
ax.set_ylabel('Latitude', fontsize=11, fontweight='bold')
ax.set_title('Machine Density Heatmap - USA (Hexbin)', fontsize=12, fontweight='bold')
cb = plt.colorbar(h, ax=ax, label='Count')

plt.tight_layout()
plt.savefig('reports/figures/07_geographic_density_usa.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ 07_geographic_density_usa.png")

# 8. BREAKDOWN RATE BY COUNTRY - DETAILED
fig, ax = plt.subplots(figsize=(10, 6))

country_stats = df.groupby('country').agg({
    'is_broken': ['sum', 'count'],
    'is_active': 'sum'
}).round(0)
country_stats.columns = ['broken', 'total', 'active']
country_stats['working'] = country_stats['total'] - country_stats['broken']
country_stats['breakdown_rate'] = (country_stats['broken'] / country_stats['total'] * 100).round(2)
country_stats['active_rate'] = (country_stats['active'] / country_stats['total'] * 100).round(2)

# Create grouped bar chart
x = np.arange(len(country_stats))
width = 0.35

bars1 = ax.bar(x - width/2, country_stats['breakdown_rate'], width, label='Breakdown Rate (%)', 
               color='#e74c3c', alpha=0.8, edgecolor='black')
ax2 = ax.twinx()
bars2 = ax2.bar(x + width/2, country_stats['active_rate'], width, label='Active Rate (%)', 
                color='#3498db', alpha=0.8, edgecolor='black')

ax.set_xlabel('Country', fontsize=11, fontweight='bold')
ax.set_ylabel('Breakdown Rate (%)', fontsize=11, fontweight='bold', color='#e74c3c')
ax2.set_ylabel('Active Rate (%)', fontsize=11, fontweight='bold', color='#3498db')
ax.set_title('Breakdown & Active Rates by Country', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(country_stats.index)
ax.tick_params(axis='y', labelcolor='#e74c3c')
ax2.tick_params(axis='y', labelcolor='#3498db')
ax.grid(True, alpha=0.3, axis='y')

# Add value labels
for i, v in enumerate(country_stats['breakdown_rate']):
    ax.text(i - width/2, v + 0.2, f'{v:.1f}%', ha='center', fontweight='bold', fontsize=9)
for i, v in enumerate(country_stats['active_rate']):
    ax2.text(i + width/2, v + 0.5, f'{v:.1f}%', ha='center', fontweight='bold', fontsize=9)

lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=10)

plt.tight_layout()
plt.savefig('reports/figures/08_country_statistics.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ 08_country_statistics.png")

# 9. INACTIVE VS BROKEN BREAKDOWN
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Check correlation
inactive_df = df[df['is_active'] == False]
active_df = df[df['is_active'] == True]

inactive_broken_pct = inactive_df['is_broken'].sum() / len(inactive_df) * 100
active_broken_pct = active_df['is_broken'].sum() / len(active_df) * 100

status_data = pd.DataFrame({
    'Status': ['Inactive Locations', 'Active Locations'],
    'Broken': [inactive_broken_pct, active_broken_pct],
    'Working': [100 - inactive_broken_pct, 100 - active_broken_pct]
})

status_data.set_index('Status')[['Working', 'Broken']].plot(kind='bar', stacked=True, ax=axes[0], 
                                                              color=['#2ecc71', '#e74c3c'], alpha=0.8, edgecolor='black')
axes[0].set_title('Machine Status: Inactive vs Active Locations (%)', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Percentage', fontsize=11, fontweight='bold')
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=45, ha='right')
axes[0].legend(['Working', 'Broken'], loc='upper right')
axes[0].set_ylim([0, 100])

# Add percentage labels
for i, row in status_data.iterrows():
    axes[0].text(i, row['Working']/2, f"{row['Working']:.1f}%", ha='center', fontweight='bold', color='white')
    axes[0].text(i, row['Working'] + row['Broken']/2, f"{row['Broken']:.1f}%", ha='center', fontweight='bold', color='white')

# Count comparison
counts_data = pd.DataFrame({
    'Status': ['Inactive', 'Active'],
    'Working': [(~df[df['is_active']==False]['is_broken']).sum(), 
                (~df[df['is_active']==True]['is_broken']).sum()],
    'Broken': [df[df['is_active']==False]['is_broken'].sum(), 
               df[df['is_active']==True]['is_broken'].sum()]
})

counts_data.set_index('Status')[['Working', 'Broken']].plot(kind='bar', ax=axes[1], 
                                                             color=['#2ecc71', '#e74c3c'], alpha=0.8, edgecolor='black')
axes[1].set_title('Machine Count: Inactive vs Active Locations', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Count', fontsize=11, fontweight='bold')
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=45, ha='right')
axes[1].legend(['Working', 'Broken'], loc='upper right')

plt.tight_layout()
plt.savefig('reports/figures/09_inactive_vs_active.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ 09_inactive_vs_active.png")

# 10. SUMMARY STATISTICS TABLE
fig, ax = plt.subplots(figsize=(12, 6))
ax.axis('tight')
ax.axis('off')

summary_data = []
for country in df['country'].unique():
    country_data = df[df['country'] == country]
    summary_data.append([
        country,
        f"{len(country_data):,}",
        f"{country_data['is_broken'].sum():,}",
        f"{(country_data['is_broken'].sum()/len(country_data)*100):.2f}%",
        f"{country_data['is_active'].sum():,}",
        f"{(country_data['is_active'].sum()/len(country_data)*100):.2f}%"
    ])

summary_df = pd.DataFrame(summary_data, 
                          columns=['Country', 'Total', 'Broken', 'Broken %', 'Active', 'Active %'])

table = ax.table(cellText=summary_df.values, colLabels=summary_df.columns,
                cellLoc='center', loc='center', colWidths=[0.15, 0.15, 0.15, 0.15, 0.15, 0.15])

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2)

# Style header
for i in range(len(summary_df.columns)):
    table[(0, i)].set_facecolor('#3498db')
    table[(0, i)].set_text_props(weight='bold', color='white')

# Alternate row colors
for i in range(1, len(summary_df) + 1):
    for j in range(len(summary_df.columns)):
        if i % 2 == 0:
            table[(i, j)].set_facecolor('#ecf0f1')
        else:
            table[(i, j)].set_facecolor('#ffffff')

plt.title('Summary Statistics by Country', fontsize=12, fontweight='bold', pad=20)
plt.savefig('reports/figures/10_summary_statistics.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ 10_summary_statistics.png")

print("=" * 80)
print("Exploratory Data Analysis complete!")
print(f"Generated 10 visualizations in reports/figures/")
