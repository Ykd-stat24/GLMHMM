"""
02 - Strategy Analysis: Perseveration & Win-Stay/Lose-Shift
=============================================================
Derive trial-by-trial behavioral strategies from session data:
  1. Win-Stay / Lose-Shift patterns across training
  2. Perseveration analysis (side bias over consecutive trials)
  3. Strategy evolution over days
  4. Cohort and genotype comparisons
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

FIGURE_DIR = Path(__file__).parent / 'figures'
FIGURE_DIR.mkdir(exist_ok=True)
DATA_DIR = Path(__file__).parent.parent

# ── Load Data ──────────────────────────────────────────────────────────
print("Loading data...")
f_df = pd.read_csv(DATA_DIR / 'F LD Data 11.08 All_processed.csv')
w_df = pd.read_csv(DATA_DIR / 'W LD Data 11.08 All_processed.csv')
f_df['Cohort'] = 'F'
w_df['Cohort'] = 'W'
df = pd.concat([f_df, w_df], ignore_index=True)

# Task labels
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
    return 'Other'

df['Task'] = df['Schedule name'].apply(simplify_task)

# ── Extract trial-level data ──────────────────────────────────────────
print("Extracting trial-level correct/incorrect sequences...")

correct_cols = [f'Trial Analysis - No. Correct ({i})' for i in range(1, 31)]
position_cols = [f'Trial Analysis - Correct Position ({i})' for i in range(1, 31)]

for col in correct_cols + position_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# ── Compute per-session WSLS and perseveration metrics ─────────────────
print("Computing WSLS and perseveration metrics...")

def compute_session_strategies(row):
    """Compute strategy metrics from 30 trial-level correct/incorrect data."""
    correct = []
    positions = []
    for i in range(1, 31):
        cc = f'Trial Analysis - No. Correct ({i})'
        pc = f'Trial Analysis - Correct Position ({i})'
        c_val = row.get(cc, np.nan)
        p_val = row.get(pc, np.nan)
        if pd.notna(c_val):
            correct.append(int(c_val))
            positions.append(p_val if pd.notna(p_val) else np.nan)

    n = len(correct)
    if n < 4:
        return pd.Series({
            'win_stay': np.nan, 'lose_shift': np.nan,
            'wsls_ratio': np.nan, 'perseveration_index': np.nan,
            'side_bias': np.nan, 'early_accuracy': np.nan,
            'late_accuracy': np.nan, 'accuracy_trend': np.nan,
            'n_trials': n, 'streak_max': np.nan,
            'win_stay_rate': np.nan, 'lose_shift_rate': np.nan
        })

    # Win-Stay / Lose-Shift
    # Win = correct on trial t; Stay = same outcome pattern continues
    # We use correct/incorrect sequences as proxy
    win_stay = 0
    win_notstay = 0
    lose_shift = 0
    lose_notshift = 0

    for t in range(1, n):
        prev_correct = correct[t - 1]
        curr_correct = correct[t]

        if prev_correct == 1:  # Won previous trial
            if curr_correct == 1:
                win_stay += 1
            else:
                win_notstay += 1
        else:  # Lost previous trial
            if curr_correct == 1:
                lose_shift += 1  # Changed strategy -> correct
            else:
                lose_notshift += 1  # Stayed with losing strategy

    total_after_win = win_stay + win_notstay
    total_after_lose = lose_shift + lose_notshift

    ws_rate = win_stay / total_after_win if total_after_win > 0 else np.nan
    ls_rate = lose_shift / total_after_lose if total_after_lose > 0 else np.nan
    wsls = (win_stay + lose_shift) / (n - 1) if n > 1 else np.nan

    # Perseveration: consecutive same-side position choices
    # Use position data to detect side bias
    if positions and not all(np.isnan(p) for p in positions if isinstance(p, (int, float))):
        valid_pos = [p for p in positions if pd.notna(p)]
        if len(valid_pos) > 0:
            # Position <= 6 = left side, > 6 = right side (12-position grid)
            sides = ['L' if p <= 6 else 'R' for p in valid_pos]
            right_pct = sum(1 for s in sides if s == 'R') / len(sides)
            side_bias = abs(right_pct - 0.5)  # 0 = balanced, 0.5 = fully biased
        else:
            side_bias = np.nan
    else:
        side_bias = np.nan

    # Perseveration index: longest run of same choice
    max_streak = 1
    current_streak = 1
    for t in range(1, n):
        if correct[t] == correct[t - 1]:
            current_streak += 1
            max_streak = max(max_streak, current_streak)
        else:
            current_streak = 1

    persev_index = max_streak / n  # Normalized by session length

    # Early vs late accuracy
    third = n // 3
    early_acc = np.mean(correct[:third]) * 100 if third > 0 else np.nan
    late_acc = np.mean(correct[-third:]) * 100 if third > 0 else np.nan
    acc_trend = late_acc - early_acc if pd.notna(early_acc) and pd.notna(late_acc) else np.nan

    return pd.Series({
        'win_stay': win_stay, 'lose_shift': lose_shift,
        'wsls_ratio': wsls, 'perseveration_index': persev_index,
        'side_bias': side_bias, 'early_accuracy': early_acc,
        'late_accuracy': late_acc, 'accuracy_trend': acc_trend,
        'n_trials': n, 'streak_max': max_streak,
        'win_stay_rate': ws_rate, 'lose_shift_rate': ls_rate
    })

# Apply to LD-relevant tasks only
ld_tasks = ['Punish Incorrect', 'LD 1 Choice', 'Reversal']
ld_df = df[df['Task'].isin(ld_tasks)].copy()

strategy_metrics = ld_df.apply(compute_session_strategies, axis=1)
ld_df = pd.concat([ld_df, strategy_metrics], axis=1)

print(f"  Computed strategies for {len(ld_df)} sessions")
print(f"  Mean WSLS ratio: {ld_df['wsls_ratio'].mean():.3f}")
print(f"  Mean Win-Stay rate: {ld_df['win_stay_rate'].mean():.3f}")
print(f"  Mean Lose-Shift rate: {ld_df['lose_shift_rate'].mean():.3f}")

# ══════════════════════════════════════════════════════════════════════
# FIGURE 1: Win-Stay and Lose-Shift rates over training days
# ══════════════════════════════════════════════════════════════════════
print("\n--- Figure 1: WSLS Rates Over Training ---")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for col_idx, cohort in enumerate(['W', 'F']):
    cdata = ld_df[ld_df['Cohort'] == cohort]

    # Win-Stay rate over days
    ax = axes[0, col_idx]
    day_ws = cdata.groupby('Day')['win_stay_rate'].agg(['mean', 'sem']).reset_index()
    ax.plot(day_ws['Day'], day_ws['mean'], 'b-o', markersize=3, linewidth=1.5)
    ax.fill_between(day_ws['Day'], day_ws['mean'] - day_ws['sem'],
                    day_ws['mean'] + day_ws['sem'], alpha=0.2, color='blue')
    ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5)
    ax.set_ylabel('Win-Stay Rate', fontsize=11)
    ax.set_title(f'{cohort} Cohort - Win-Stay', fontsize=12)
    ax.set_ylim(0, 1.05)

    # Lose-Shift rate over days
    ax = axes[1, col_idx]
    day_ls = cdata.groupby('Day')['lose_shift_rate'].agg(['mean', 'sem']).reset_index()
    ax.plot(day_ls['Day'], day_ls['mean'], 'r-o', markersize=3, linewidth=1.5)
    ax.fill_between(day_ls['Day'], day_ls['mean'] - day_ls['sem'],
                    day_ls['mean'] + day_ls['sem'], alpha=0.2, color='red')
    ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('Training Day', fontsize=11)
    ax.set_ylabel('Lose-Shift Rate', fontsize=11)
    ax.set_title(f'{cohort} Cohort - Lose-Shift', fontsize=12)
    ax.set_ylim(0, 1.05)

fig.suptitle('Win-Stay / Lose-Shift Strategy Evolution', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURE_DIR / 'fig07_wsls_over_days.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig07_wsls_over_days.png")

# ══════════════════════════════════════════════════════════════════════
# FIGURE 2: WSLS by genotype
# ══════════════════════════════════════════════════════════════════════
print("\n--- Figure 2: WSLS by Genotype ---")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

metrics = [('wsls_ratio', 'WSLS Ratio'), ('win_stay_rate', 'Win-Stay Rate'),
           ('lose_shift_rate', 'Lose-Shift Rate')]

for ax, (metric, label) in zip(axes, metrics):
    genotypes = sorted(ld_df['Genotype'].dropna().unique())
    geno_data = []
    for g in genotypes:
        vals = ld_df[ld_df['Genotype'] == g][metric].dropna()
        if len(vals) > 0:
            geno_data.append({'Genotype': g, 'values': vals})

    if geno_data:
        plot_df = pd.DataFrame({
            'Genotype': np.concatenate([[d['Genotype']] * len(d['values']) for d in geno_data]),
            metric: np.concatenate([d['values'].values for d in geno_data])
        })
        sns.boxplot(data=plot_df, x='Genotype', y=metric, ax=ax,
                    palette='Set2', showfliers=False)
        sns.stripplot(data=plot_df, x='Genotype', y=metric, ax=ax,
                      color='black', alpha=0.15, size=2)

    ax.set_ylabel(label, fontsize=11)
    ax.set_title(label, fontsize=12)
    ax.axhline(0.5, color='gray', linestyle='--', alpha=0.5)

fig.suptitle('Strategy Metrics by Genotype', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURE_DIR / 'fig08_wsls_by_genotype.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig08_wsls_by_genotype.png")

# ══════════════════════════════════════════════════════════════════════
# FIGURE 3: Perseveration analysis
# ══════════════════════════════════════════════════════════════════════
print("\n--- Figure 3: Perseveration Analysis ---")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Panel A: Perseveration index over days
ax = axes[0]
for cohort, color in [('W', '#2196F3'), ('F', '#F44336')]:
    cdata = ld_df[ld_df['Cohort'] == cohort]
    day_stats = cdata.groupby('Day')['perseveration_index'].agg(['mean', 'sem']).reset_index()
    ax.plot(day_stats['Day'], day_stats['mean'], color=color, linewidth=2,
            label=f'{cohort} Cohort', marker='o', markersize=3)
    ax.fill_between(day_stats['Day'],
                    day_stats['mean'] - day_stats['sem'],
                    day_stats['mean'] + day_stats['sem'],
                    color=color, alpha=0.15)
ax.set_xlabel('Training Day')
ax.set_ylabel('Perseveration Index')
ax.set_title('Perseveration Over Training')
ax.legend()

# Panel B: Side bias over days
ax = axes[1]
for cohort, color in [('W', '#2196F3'), ('F', '#F44336')]:
    cdata = ld_df[ld_df['Cohort'] == cohort]
    day_stats = cdata.groupby('Day')['side_bias'].agg(['mean', 'sem']).reset_index()
    if not day_stats.empty and day_stats['mean'].notna().any():
        ax.plot(day_stats['Day'], day_stats['mean'], color=color, linewidth=2,
                label=f'{cohort} Cohort', marker='o', markersize=3)
        ax.fill_between(day_stats['Day'],
                        day_stats['mean'] - day_stats['sem'],
                        day_stats['mean'] + day_stats['sem'],
                        color=color, alpha=0.15)
ax.set_xlabel('Training Day')
ax.set_ylabel('Side Bias (|P(right) - 0.5|)')
ax.set_title('Side Bias Over Training')
ax.legend()

# Panel C: Early vs Late session accuracy
ax = axes[2]
valid = ld_df[['early_accuracy', 'late_accuracy']].dropna()
if len(valid) > 0:
    ax.scatter(valid['early_accuracy'], valid['late_accuracy'],
               alpha=0.3, s=15, color='steelblue')
    ax.plot([0, 100], [0, 100], 'k--', alpha=0.5, label='No change')
    ax.set_xlabel('Early-Session Accuracy (%)')
    ax.set_ylabel('Late-Session Accuracy (%)')
    ax.set_title('Within-Session Improvement')
    ax.legend()
    ax.set_xlim(0, 105)
    ax.set_ylim(0, 105)

fig.suptitle('Perseveration & Behavioral Patterns', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURE_DIR / 'fig09_perseveration.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig09_perseveration.png")

# ══════════════════════════════════════════════════════════════════════
# FIGURE 4: Strategy-Accuracy relationship
# ══════════════════════════════════════════════════════════════════════
print("\n--- Figure 4: Strategy-Accuracy Relationships ---")

ld_df['session_accuracy'] = ld_df[[f'Trial Analysis - No. Correct ({i})'
                                    for i in range(1, 31)
                                    if f'Trial Analysis - No. Correct ({i})' in ld_df.columns
                                    ]].mean(axis=1) * 100

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# WSLS vs accuracy
ax = axes[0]
valid = ld_df[['wsls_ratio', 'session_accuracy']].dropna()
ax.scatter(valid['wsls_ratio'], valid['session_accuracy'],
           alpha=0.3, s=15, color='steelblue')
if len(valid) > 5:
    z = np.polyfit(valid['wsls_ratio'], valid['session_accuracy'], 1)
    x_line = np.linspace(valid['wsls_ratio'].min(), valid['wsls_ratio'].max(), 50)
    ax.plot(x_line, np.polyval(z, x_line), 'r-', linewidth=2)
    corr = valid['wsls_ratio'].corr(valid['session_accuracy'])
    ax.set_title(f'WSLS vs Accuracy (r={corr:.3f})')
ax.set_xlabel('WSLS Ratio')
ax.set_ylabel('Session Accuracy (%)')

# Win-Stay vs accuracy
ax = axes[1]
valid = ld_df[['win_stay_rate', 'session_accuracy']].dropna()
ax.scatter(valid['win_stay_rate'], valid['session_accuracy'],
           alpha=0.3, s=15, color='forestgreen')
if len(valid) > 5:
    corr = valid['win_stay_rate'].corr(valid['session_accuracy'])
    z = np.polyfit(valid['win_stay_rate'], valid['session_accuracy'], 1)
    x_line = np.linspace(valid['win_stay_rate'].min(), valid['win_stay_rate'].max(), 50)
    ax.plot(x_line, np.polyval(z, x_line), 'r-', linewidth=2)
    ax.set_title(f'Win-Stay vs Accuracy (r={corr:.3f})')
ax.set_xlabel('Win-Stay Rate')
ax.set_ylabel('Session Accuracy (%)')

# Perseveration vs accuracy
ax = axes[2]
valid = ld_df[['perseveration_index', 'session_accuracy']].dropna()
ax.scatter(valid['perseveration_index'], valid['session_accuracy'],
           alpha=0.3, s=15, color='darkorange')
if len(valid) > 5:
    corr = valid['perseveration_index'].corr(valid['session_accuracy'])
    z = np.polyfit(valid['perseveration_index'], valid['session_accuracy'], 1)
    x_line = np.linspace(valid['perseveration_index'].min(),
                         valid['perseveration_index'].max(), 50)
    ax.plot(x_line, np.polyval(z, x_line), 'r-', linewidth=2)
    ax.set_title(f'Perseveration vs Accuracy (r={corr:.3f})')
ax.set_xlabel('Perseveration Index')
ax.set_ylabel('Session Accuracy (%)')

fig.suptitle('Strategy-Accuracy Relationships', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURE_DIR / 'fig10_strategy_accuracy.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig10_strategy_accuracy.png")

# ══════════════════════════════════════════════════════════════════════
# FIGURE 5: Individual animal strategy profiles
# ══════════════════════════════════════════════════════════════════════
print("\n--- Figure 5: Animal Strategy Profiles ---")

# Compute per-animal average strategy metrics
animal_stats = ld_df.groupby(['Animal ID', 'Cohort', 'Genotype']).agg({
    'wsls_ratio': 'mean',
    'win_stay_rate': 'mean',
    'lose_shift_rate': 'mean',
    'perseveration_index': 'mean',
    'session_accuracy': 'mean',
    'side_bias': 'mean'
}).reset_index()

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Scatter: Win-Stay vs Lose-Shift colored by accuracy
ax = axes[0]
valid = animal_stats.dropna(subset=['win_stay_rate', 'lose_shift_rate', 'session_accuracy'])
sc = ax.scatter(valid['win_stay_rate'], valid['lose_shift_rate'],
                c=valid['session_accuracy'], cmap='RdYlGn',
                vmin=40, vmax=100, s=50, edgecolors='black', linewidth=0.5)
plt.colorbar(sc, ax=ax, label='Mean Accuracy (%)')
ax.set_xlabel('Mean Win-Stay Rate', fontsize=11)
ax.set_ylabel('Mean Lose-Shift Rate', fontsize=11)
ax.set_title('Individual Strategy Profiles', fontsize=12)
ax.axhline(0.5, color='gray', linestyle='--', alpha=0.3)
ax.axvline(0.5, color='gray', linestyle='--', alpha=0.3)

# Quadrant labels
ax.text(0.75, 0.85, 'Adaptive\n(high WS + LS)', transform=ax.transAxes,
        ha='center', fontsize=8, color='green', alpha=0.7)
ax.text(0.25, 0.15, 'Disengaged\n(low WS + LS)', transform=ax.transAxes,
        ha='center', fontsize=8, color='red', alpha=0.7)
ax.text(0.75, 0.15, 'Perseverative\n(high WS, low LS)', transform=ax.transAxes,
        ha='center', fontsize=8, color='orange', alpha=0.7)
ax.text(0.25, 0.85, 'Exploratory\n(low WS, high LS)', transform=ax.transAxes,
        ha='center', fontsize=8, color='blue', alpha=0.7)

# Scatter: WSLS vs Perseveration colored by genotype
ax = axes[1]
geno_colors = {'+': '#2196F3', '+/-': '#FF9800', '-/-': '#F44336',
               '-': '#F44336', 'B6': '#2196F3'}
for geno in sorted(animal_stats['Genotype'].dropna().unique()):
    gdata = animal_stats[animal_stats['Genotype'] == geno]
    color = geno_colors.get(str(geno).strip(), '#999999')
    ax.scatter(gdata['wsls_ratio'], gdata['perseveration_index'],
               color=color, s=50, label=f'Genotype {geno}',
               edgecolors='black', linewidth=0.5, alpha=0.7)
ax.set_xlabel('Mean WSLS Ratio', fontsize=11)
ax.set_ylabel('Mean Perseveration Index', fontsize=11)
ax.set_title('WSLS vs Perseveration by Genotype', fontsize=12)
ax.legend(fontsize=9)

fig.suptitle('Per-Animal Strategy Profiles', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURE_DIR / 'fig11_animal_profiles.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig11_animal_profiles.png")

# ══════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("STRATEGY ANALYSIS SUMMARY")
print("="*60)
print(f"\nOverall WSLS ratio: {ld_df['wsls_ratio'].mean():.3f} +/- {ld_df['wsls_ratio'].std():.3f}")
print(f"Win-Stay rate: {ld_df['win_stay_rate'].mean():.3f} +/- {ld_df['win_stay_rate'].std():.3f}")
print(f"Lose-Shift rate: {ld_df['lose_shift_rate'].mean():.3f} +/- {ld_df['lose_shift_rate'].std():.3f}")
print(f"Perseveration index: {ld_df['perseveration_index'].mean():.3f} +/- {ld_df['perseveration_index'].std():.3f}")

print("\nBy Genotype:")
for geno in sorted(ld_df['Genotype'].dropna().unique()):
    gdata = ld_df[ld_df['Genotype'] == geno]
    print(f"  {geno}: WSLS={gdata['wsls_ratio'].mean():.3f}, "
          f"WS={gdata['win_stay_rate'].mean():.3f}, "
          f"LS={gdata['lose_shift_rate'].mean():.3f}, "
          f"Persev={gdata['perseveration_index'].mean():.3f}")

print("\n--- Strategy Analysis Complete ---")
