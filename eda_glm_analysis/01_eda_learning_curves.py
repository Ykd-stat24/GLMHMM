"""
01 - Exploratory Data Analysis: Learning Curves & Trial-Level Accuracy
======================================================================
Starting simple: visualize raw behavioral data before any modeling.

Uses "Trial Analysis - No. Correct (1)" through "(30)" columns to plot:
  1. Per-animal learning curves across training days
  2. Cohort-level accuracy trajectories (mean +/- SEM)
  3. Within-session accuracy patterns (trial position effects)
  4. Task progression and accuracy by task stage
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ── Configuration ──────────────────────────────────────────────────────
FIGURE_DIR = Path(__file__).parent / 'figures'
FIGURE_DIR.mkdir(exist_ok=True)
DATA_DIR = Path(__file__).parent.parent

# ── Load Data ──────────────────────────────────────────────────────────
print("Loading session-level data...")
f_df = pd.read_csv(DATA_DIR / 'F LD Data 11.08 All_processed.csv')
w_df = pd.read_csv(DATA_DIR / 'W LD Data 11.08 All_processed.csv')

# Add cohort labels
f_df['Cohort'] = 'F'
w_df['Cohort'] = 'W'

# Combine
df = pd.concat([f_df, w_df], ignore_index=True)
print(f"  F cohort: {f_df['Animal ID'].nunique()} animals, {len(f_df)} sessions")
print(f"  W cohort: {w_df['Animal ID'].nunique()} animals, {len(w_df)} sessions")

# ── Extract trial-level correct/incorrect ──────────────────────────────
trial_correct_cols = [f'Trial Analysis - No. Correct ({i})' for i in range(1, 31)]

# Verify columns exist
available_cols = [c for c in trial_correct_cols if c in df.columns]
print(f"  Trial columns available: {len(available_cols)} of 30")

# Convert to numeric (handle '-' and empty values)
for col in available_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Compute session-level accuracy from trial data
df['trial_accuracy'] = df[available_cols].mean(axis=1) * 100
df['trials_completed'] = df[available_cols].notna().sum(axis=1)

# ── Identify task stages ──────────────────────────────────────────────
print("\nTask stages found:")
print(df['Schedule name'].value_counts().to_string())

# Create simplified task labels
def simplify_task(name):
    name = str(name).lower()
    if 'initial touch' in name:
        return 'Initial Touch'
    elif 'must touch' in name:
        return 'Must Touch'
    elif 'punish incorrect' in name:
        return 'Punish Incorrect'
    elif '1 choice v2' in name or 'ld 1 choice' in name:
        return 'LD 1 Choice'
    elif 'reversal' in name:
        return 'Reversal'
    else:
        return 'Other'

df['Task'] = df['Schedule name'].apply(simplify_task)

# ══════════════════════════════════════════════════════════════════════
# FIGURE 1: Individual learning curves (accuracy over days)
# ══════════════════════════════════════════════════════════════════════
print("\n--- Figure 1: Individual Learning Curves ---")

fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=True)

for ax, cohort in zip(axes, ['W', 'F']):
    cdata = df[df['Cohort'] == cohort]
    animals = sorted(cdata['Animal ID'].unique())

    # Color by genotype
    genotypes = cdata.groupby('Animal ID')['Genotype'].first()

    for animal in animals:
        adata = cdata[cdata['Animal ID'] == animal].sort_values('Day')
        geno = genotypes.get(animal, '?')
        color = '#2196F3' if '+' in str(geno) and '-' not in str(geno) else \
                '#F44336' if '-/-' in str(geno) else \
                '#FF9800' if '+/-' in str(geno) else '#999999'
        alpha = 0.4
        ax.plot(adata['Day'], adata['trial_accuracy'],
                color=color, alpha=alpha, linewidth=0.8)

    # Add cohort mean
    cohort_mean = cdata.groupby('Day')['trial_accuracy'].agg(['mean', 'sem']).reset_index()
    ax.plot(cohort_mean['Day'], cohort_mean['mean'], 'k-', linewidth=2.5, label='Mean')
    ax.fill_between(cohort_mean['Day'],
                    cohort_mean['mean'] - cohort_mean['sem'],
                    cohort_mean['mean'] + cohort_mean['sem'],
                    color='black', alpha=0.15)

    ax.axhline(50, color='gray', linestyle='--', alpha=0.5, label='Chance')
    ax.set_xlabel('Training Day', fontsize=12)
    ax.set_title(f'{cohort} Cohort', fontsize=14)
    ax.set_ylim(0, 105)
    ax.legend(fontsize=9)

axes[0].set_ylabel('Accuracy (%)', fontsize=12)
fig.suptitle('Individual Learning Curves Across Training Days', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURE_DIR / 'fig01_individual_learning_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig01_individual_learning_curves.png")

# ══════════════════════════════════════════════════════════════════════
# FIGURE 2: Accuracy by task stage
# ══════════════════════════════════════════════════════════════════════
print("\n--- Figure 2: Accuracy by Task Stage ---")

# Order tasks by typical progression
task_order = ['Initial Touch', 'Must Touch', 'Punish Incorrect', 'LD 1 Choice', 'Reversal']
task_order = [t for t in task_order if t in df['Task'].values]

fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

for ax, cohort in zip(axes, ['W', 'F']):
    cdata = df[df['Cohort'] == cohort]
    task_data = cdata[cdata['Task'].isin(task_order)]

    sns.boxplot(data=task_data, x='Task', y='trial_accuracy',
                order=task_order, ax=ax, palette='Set2',
                showfliers=False, width=0.6)
    sns.stripplot(data=task_data, x='Task', y='trial_accuracy',
                  order=task_order, ax=ax, color='black', alpha=0.2, size=2)

    ax.axhline(50, color='gray', linestyle='--', alpha=0.5)
    ax.set_title(f'{cohort} Cohort', fontsize=14)
    ax.set_xlabel('')
    ax.tick_params(axis='x', rotation=30)

axes[0].set_ylabel('Session Accuracy (%)', fontsize=12)
fig.suptitle('Accuracy Distribution by Task Stage', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURE_DIR / 'fig02_accuracy_by_task.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig02_accuracy_by_task.png")

# ══════════════════════════════════════════════════════════════════════
# FIGURE 3: Within-session accuracy patterns (trial position)
# ══════════════════════════════════════════════════════════════════════
print("\n--- Figure 3: Within-Session Trial-by-Trial Accuracy ---")

# Focus on tasks where accuracy is meaningful (Punish Incorrect onward)
meaningful_tasks = ['Punish Incorrect', 'LD 1 Choice', 'Reversal']
task_df = df[df['Task'].isin(meaningful_tasks)]

# Build trial-position accuracy matrix
trial_accuracy_by_pos = {}
for i in range(1, 31):
    col = f'Trial Analysis - No. Correct ({i})'
    if col in task_df.columns:
        trial_accuracy_by_pos[i] = task_df[col].mean() * 100

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Panel A: Overall within-session pattern
positions = list(trial_accuracy_by_pos.keys())
accuracies = list(trial_accuracy_by_pos.values())
axes[0].bar(positions, accuracies, color='steelblue', alpha=0.7, edgecolor='navy')
axes[0].axhline(50, color='red', linestyle='--', alpha=0.5, label='Chance')
axes[0].set_xlabel('Trial Position in Session', fontsize=12)
axes[0].set_ylabel('Accuracy (%)', fontsize=12)
axes[0].set_title('Mean Accuracy by Trial Position\n(Punish Incorrect + LD tasks)', fontsize=12)
axes[0].legend()

# Panel B: By cohort
for cohort, color, marker in [('W', '#2196F3', 'o'), ('F', '#F44336', 's')]:
    cdata = task_df[task_df['Cohort'] == cohort]
    cohort_acc = []
    for i in range(1, 31):
        col = f'Trial Analysis - No. Correct ({i})'
        if col in cdata.columns:
            cohort_acc.append(cdata[col].mean() * 100)
        else:
            cohort_acc.append(np.nan)
    axes[1].plot(range(1, 31), cohort_acc, color=color, marker=marker,
                 markersize=4, label=f'{cohort} Cohort', linewidth=1.5)

axes[1].axhline(50, color='gray', linestyle='--', alpha=0.5)
axes[1].set_xlabel('Trial Position in Session', fontsize=12)
axes[1].set_ylabel('Accuracy (%)', fontsize=12)
axes[1].set_title('Within-Session Accuracy by Cohort', fontsize=12)
axes[1].legend()

plt.tight_layout()
plt.savefig(FIGURE_DIR / 'fig03_within_session_accuracy.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig03_within_session_accuracy.png")

# ══════════════════════════════════════════════════════════════════════
# FIGURE 4: Genotype comparison - learning trajectories
# ══════════════════════════════════════════════════════════════════════
print("\n--- Figure 4: Learning Trajectories by Genotype ---")

# Get unique genotypes
genotypes = df['Genotype'].dropna().unique()
print(f"  Genotypes found: {genotypes}")

# Use LD tasks only for cleaner comparison
ld_df = df[df['Task'].isin(['Punish Incorrect', 'LD 1 Choice'])]

fig, ax = plt.subplots(figsize=(12, 6))

geno_colors = {'+': '#2196F3', '+/-': '#FF9800', '-/-': '#F44336',
               '-': '#F44336', 'B6': '#2196F3'}

for geno in sorted(genotypes):
    gdata = ld_df[ld_df['Genotype'] == geno]
    if len(gdata) < 5:
        continue

    color = geno_colors.get(str(geno).strip(), '#999999')

    # Group by day and compute stats
    day_stats = gdata.groupby('Day')['trial_accuracy'].agg(['mean', 'sem', 'count']).reset_index()
    day_stats = day_stats[day_stats['count'] >= 2]  # need at least 2 animals

    ax.plot(day_stats['Day'], day_stats['mean'], color=color, linewidth=2,
            label=f'Genotype {geno} (n={gdata["Animal ID"].nunique()})')
    ax.fill_between(day_stats['Day'],
                    day_stats['mean'] - day_stats['sem'],
                    day_stats['mean'] + day_stats['sem'],
                    color=color, alpha=0.15)

ax.axhline(50, color='gray', linestyle='--', alpha=0.5, label='Chance')
ax.set_xlabel('Training Day', fontsize=12)
ax.set_ylabel('Accuracy (%)', fontsize=12)
ax.set_title('Learning Trajectories by Genotype (LD Tasks)', fontsize=15, fontweight='bold')
ax.legend(fontsize=10)
ax.set_ylim(0, 105)
plt.tight_layout()
plt.savefig(FIGURE_DIR / 'fig04_genotype_learning.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig04_genotype_learning.png")

# ══════════════════════════════════════════════════════════════════════
# FIGURE 5: Heatmap of individual animal accuracy over days
# ══════════════════════════════════════════════════════════════════════
print("\n--- Figure 5: Individual Animal Accuracy Heatmaps ---")

fig, axes = plt.subplots(2, 1, figsize=(16, 12))

for ax, cohort in zip(axes, ['W', 'F']):
    cdata = df[df['Cohort'] == cohort]
    animals = sorted(cdata['Animal ID'].unique())

    # Build accuracy matrix: animals x days
    days = sorted(cdata['Day'].unique())
    acc_matrix = pd.DataFrame(index=animals, columns=days, dtype=float)

    for animal in animals:
        adata = cdata[cdata['Animal ID'] == animal]
        for _, row in adata.iterrows():
            acc_matrix.loc[animal, row['Day']] = row['trial_accuracy']

    # Sort animals by mean accuracy
    acc_matrix['mean_acc'] = acc_matrix.mean(axis=1)
    acc_matrix = acc_matrix.sort_values('mean_acc', ascending=False)
    acc_matrix = acc_matrix.drop('mean_acc', axis=1)

    # Plot heatmap
    sns.heatmap(acc_matrix.astype(float), ax=ax, cmap='RdYlGn',
                vmin=0, vmax=100, center=50,
                cbar_kws={'label': 'Accuracy (%)'},
                xticklabels=5, yticklabels=True)
    ax.set_title(f'{cohort} Cohort - Per-Animal Accuracy by Training Day', fontsize=13)
    ax.set_xlabel('Training Day')
    ax.set_ylabel('Animal ID')

plt.tight_layout()
plt.savefig(FIGURE_DIR / 'fig05_accuracy_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig05_accuracy_heatmap.png")

# ══════════════════════════════════════════════════════════════════════
# FIGURE 6: Number of sessions per animal and task progression
# ══════════════════════════════════════════════════════════════════════
print("\n--- Figure 6: Session Counts and Task Progression ---")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax, cohort in zip(axes, ['W', 'F']):
    cdata = df[df['Cohort'] == cohort]

    # Count sessions per task per animal
    task_counts = cdata.groupby(['Animal ID', 'Task']).size().unstack(fill_value=0)
    task_counts = task_counts[[t for t in task_order if t in task_counts.columns]]

    task_counts.plot(kind='bar', stacked=True, ax=ax, colormap='Set2', width=0.8)
    ax.set_title(f'{cohort} Cohort - Sessions per Task', fontsize=13)
    ax.set_xlabel('Animal ID')
    ax.set_ylabel('Number of Sessions')
    ax.legend(title='Task', fontsize=8, title_fontsize=9)
    ax.tick_params(axis='x', rotation=90, labelsize=7)

plt.tight_layout()
plt.savefig(FIGURE_DIR / 'fig06_session_counts.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig06_session_counts.png")

# ══════════════════════════════════════════════════════════════════════
# Print Summary Statistics
# ══════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("SUMMARY STATISTICS")
print("="*60)

for cohort in ['W', 'F']:
    cdata = df[df['Cohort'] == cohort]
    print(f"\n{cohort} Cohort:")
    print(f"  Animals: {cdata['Animal ID'].nunique()}")
    print(f"  Total sessions: {len(cdata)}")
    print(f"  Days range: {cdata['Day'].min()} - {cdata['Day'].max()}")
    print(f"  Genotypes: {dict(cdata.groupby('Genotype')['Animal ID'].nunique())}")
    print(f"  Tasks: {dict(cdata['Task'].value_counts())}")

    # Accuracy by task
    for task in task_order:
        tdata = cdata[cdata['Task'] == task]
        if len(tdata) > 0:
            print(f"    {task}: mean acc = {tdata['trial_accuracy'].mean():.1f}% "
                  f"(n={len(tdata)} sessions)")

print("\n--- EDA Complete ---")
