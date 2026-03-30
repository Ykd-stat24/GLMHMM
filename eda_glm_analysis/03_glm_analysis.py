"""
03 - Generalized Linear Model (GLM) Analysis
==============================================
Simple logistic regression (GLM) BEFORE adding HMM complexity.
This is the foundational model -- single-state logistic regression asking:
  "What predicts correct vs incorrect responses?"

Predictors:
  - Training day (experience)
  - Trial position within session
  - Previous trial outcome (win/lose)
  - Previous trial side (perseveration proxy)
  - Cumulative accuracy (running performance)

Models fitted:
  1. Basic GLM: Day + Trial position
  2. Strategy GLM: + Previous outcome + Previous side
  3. Full GLM: + Interactions
  4. Per-animal GLMs to capture individual differences
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

FIGURE_DIR = Path(__file__).parent / 'figures'
FIGURE_DIR.mkdir(exist_ok=True)
DATA_DIR = Path(__file__).parent.parent

# ── Load and prepare trial-level data ──────────────────────────────────
print("Loading and reshaping data to trial level...")

f_df = pd.read_csv(DATA_DIR / 'F LD Data 11.08 All_processed.csv')
w_df = pd.read_csv(DATA_DIR / 'W LD Data 11.08 All_processed.csv')
f_df['Cohort'] = 'F'
w_df['Cohort'] = 'W'
df = pd.concat([f_df, w_df], ignore_index=True)

def simplify_task(name):
    name = str(name).lower()
    if 'punish incorrect' in name:
        return 'Punish Incorrect'
    elif '1 choice v2' in name or 'ld 1 choice' in name:
        return 'LD 1 Choice'
    elif 'reversal' in name:
        return 'Reversal'
    return 'Other'

df['Task'] = df['Schedule name'].apply(simplify_task)

# Focus on tasks with correct/incorrect outcomes
ld_df = df[df['Task'].isin(['Punish Incorrect', 'LD 1 Choice', 'Reversal'])].copy()

# Reshape: each row = one trial
trials = []
for idx, row in ld_df.iterrows():
    animal = row['Animal ID']
    day = row['Day']
    cohort = row['Cohort']
    genotype = row.get('Genotype', np.nan)
    task = row['Task']

    for t in range(1, 31):
        correct_col = f'Trial Analysis - No. Correct ({t})'
        pos_col = f'Trial Analysis - Correct Position ({t})'

        correct_val = row.get(correct_col, np.nan)
        if pd.isna(correct_val):
            continue
        correct_val = pd.to_numeric(correct_val, errors='coerce')
        if pd.isna(correct_val):
            continue

        pos_val = pd.to_numeric(row.get(pos_col, np.nan), errors='coerce')

        trials.append({
            'animal_id': animal,
            'day': day,
            'cohort': cohort,
            'genotype': genotype,
            'task': task,
            'trial_in_session': t,
            'correct': int(correct_val),
            'correct_position': pos_val
        })

trial_df = pd.DataFrame(trials)
print(f"  Total trials: {len(trial_df)}")
print(f"  Animals: {trial_df['animal_id'].nunique()}")

# ── Engineer features ──────────────────────────────────────────────────
print("Engineering features...")

# Sort by animal, day, trial
trial_df = trial_df.sort_values(['animal_id', 'day', 'trial_in_session']).reset_index(drop=True)

# Previous trial features (within-session)
trial_df['prev_correct'] = trial_df.groupby(['animal_id', 'day'])['correct'].shift(1)
trial_df['prev_position'] = trial_df.groupby(['animal_id', 'day'])['correct_position'].shift(1)

# Session progression (0 to 1)
trial_df['session_progress'] = (trial_df['trial_in_session'] - 1) / 29.0

# Same side as previous trial
trial_df['same_side'] = (trial_df['correct_position'] == trial_df['prev_position']).astype(float)
trial_df.loc[trial_df['prev_position'].isna(), 'same_side'] = np.nan

# Running accuracy within session
trial_df['running_acc'] = trial_df.groupby(['animal_id', 'day'])['correct'].transform(
    lambda x: x.expanding().mean().shift(1)
)

# Cumulative experience (total trials before this one for this animal)
trial_df['cum_trials'] = trial_df.groupby('animal_id').cumcount()
max_trials = trial_df.groupby('animal_id')['cum_trials'].transform('max')
trial_df['experience'] = trial_df['cum_trials'] / max_trials.replace(0, 1)

# Side encoding: left vs right correct position
trial_df['side_right'] = (trial_df['correct_position'] > 6).astype(float)

# Drop first trial of each session (no previous data)
model_df = trial_df.dropna(subset=['prev_correct', 'session_progress', 'running_acc']).copy()
print(f"  Trials with complete features: {len(model_df)}")

# ══════════════════════════════════════════════════════════════════════
# MODEL 1: Basic GLM (day + trial position)
# ══════════════════════════════════════════════════════════════════════
print("\n--- Model 1: Basic GLM ---")

features_basic = ['day', 'session_progress']
X_basic = model_df[features_basic].values
y = model_df['correct'].values

scaler = StandardScaler()
X_basic_scaled = scaler.fit_transform(X_basic)

# Fit with statsmodels for detailed output
X_sm = sm.add_constant(X_basic_scaled)
logit_basic = sm.Logit(y, X_sm).fit(disp=0)
print(logit_basic.summary2().tables[1].to_string())

# Cross-validated accuracy
lr_basic = LogisticRegression(max_iter=1000)
cv_scores = cross_val_score(lr_basic, X_basic_scaled, y, cv=5, scoring='accuracy')
print(f"\n  5-fold CV accuracy: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

# ══════════════════════════════════════════════════════════════════════
# MODEL 2: Strategy GLM (+ prev outcome + same side)
# ══════════════════════════════════════════════════════════════════════
print("\n--- Model 2: Strategy GLM ---")

features_strategy = ['day', 'session_progress', 'prev_correct', 'running_acc']
valid_mask = model_df[features_strategy].notna().all(axis=1)
X_strat = model_df.loc[valid_mask, features_strategy].values
y_strat = model_df.loc[valid_mask, 'correct'].values

scaler2 = StandardScaler()
X_strat_scaled = scaler2.fit_transform(X_strat)

X_sm2 = sm.add_constant(X_strat_scaled)
logit_strat = sm.Logit(y_strat, X_sm2).fit(disp=0)
print(logit_strat.summary2().tables[1].to_string())

lr_strat = LogisticRegression(max_iter=1000)
cv_strat = cross_val_score(lr_strat, X_strat_scaled, y_strat, cv=5, scoring='accuracy')
print(f"\n  5-fold CV accuracy: {cv_strat.mean():.4f} +/- {cv_strat.std():.4f}")

# ══════════════════════════════════════════════════════════════════════
# MODEL 3: Full GLM (+ experience + side)
# ══════════════════════════════════════════════════════════════════════
print("\n--- Model 3: Full GLM ---")

features_full = ['day', 'session_progress', 'prev_correct', 'running_acc',
                  'experience', 'side_right']
valid_mask3 = model_df[features_full].notna().all(axis=1)
X_full = model_df.loc[valid_mask3, features_full].values
y_full = model_df.loc[valid_mask3, 'correct'].values

scaler3 = StandardScaler()
X_full_scaled = scaler3.fit_transform(X_full)

X_sm3 = sm.add_constant(X_full_scaled)
logit_full = sm.Logit(y_full, X_sm3).fit(disp=0)
print(logit_full.summary2().tables[1].to_string())

lr_full = LogisticRegression(max_iter=1000)
cv_full = cross_val_score(lr_full, X_full_scaled, y_full, cv=5, scoring='accuracy')
print(f"\n  5-fold CV accuracy: {cv_full.mean():.4f} +/- {cv_full.std():.4f}")

# ══════════════════════════════════════════════════════════════════════
# FIGURE 1: Model comparison
# ══════════════════════════════════════════════════════════════════════
print("\n--- Figure 1: Model Comparison ---")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Panel A: CV accuracy comparison
ax = axes[0]
models = ['Basic\n(day + trial pos)', 'Strategy\n(+ prev outcome)', 'Full\n(+ experience + side)']
cv_means = [cv_scores.mean(), cv_strat.mean(), cv_full.mean()]
cv_stds = [cv_scores.std(), cv_strat.std(), cv_full.std()]
bars = ax.bar(models, cv_means, yerr=cv_stds, capsize=5, color=['#90CAF9', '#66BB6A', '#FF8A65'],
              edgecolor='black')
ax.set_ylabel('5-fold CV Accuracy', fontsize=11)
ax.set_title('Model Comparison (Cross-Validated)', fontsize=12)
ax.axhline(0.5, color='red', linestyle='--', alpha=0.5, label='Chance')
ax.legend()

# Add AIC values
aics = [logit_basic.aic, logit_strat.aic, logit_full.aic]
for bar, aic in zip(bars, aics):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
            f'AIC={aic:.0f}', ha='center', fontsize=8)

# Panel B: Coefficient magnitudes for full model
ax = axes[1]
coef_names = ['Intercept'] + features_full
coefs = logit_full.params
conf = logit_full.conf_int()
pvals = logit_full.pvalues

colors = ['green' if p < 0.05 else 'gray' for p in pvals]
y_pos = np.arange(len(coef_names))
ax.barh(y_pos, coefs, color=colors, edgecolor='black', alpha=0.7)
ax.errorbar(coefs, y_pos,
            xerr=[coefs - conf[:, 0], conf[:, 1] - coefs],
            fmt='none', color='black', capsize=3)
ax.set_yticks(y_pos)
ax.set_yticklabels(coef_names)
ax.axvline(0, color='black', linestyle='-', linewidth=0.5)
ax.set_xlabel('Coefficient (log-odds)', fontsize=11)
ax.set_title('Full Model Coefficients\n(green = p<0.05)', fontsize=12)

plt.tight_layout()
plt.savefig(FIGURE_DIR / 'fig12_glm_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig12_glm_comparison.png")

# ══════════════════════════════════════════════════════════════════════
# MODEL 4: Per-animal GLMs
# ══════════════════════════════════════════════════════════════════════
print("\n--- Model 4: Per-Animal GLMs ---")

features_per_animal = ['day', 'session_progress', 'prev_correct', 'running_acc']
animal_coefs = []

for animal in sorted(model_df['animal_id'].unique(), key=str):
    adata = model_df[model_df['animal_id'] == animal]
    valid = adata[features_per_animal + ['correct']].dropna()

    if len(valid) < 20:
        continue

    X_a = valid[features_per_animal].values
    y_a = valid['correct'].values

    # Skip if all same outcome
    if y_a.std() == 0:
        continue

    try:
        scaler_a = StandardScaler()
        X_a_s = scaler_a.fit_transform(X_a)
        lr_a = LogisticRegression(max_iter=1000)
        lr_a.fit(X_a_s, y_a)

        cohort = adata['cohort'].iloc[0]
        genotype = adata['genotype'].iloc[0]

        coef_dict = {'animal_id': animal, 'cohort': cohort, 'genotype': genotype,
                     'n_trials': len(valid), 'accuracy': y_a.mean()}
        for i, feat in enumerate(features_per_animal):
            coef_dict[feat] = lr_a.coef_[0][i]
        coef_dict['intercept'] = lr_a.intercept_[0]

        animal_coefs.append(coef_dict)
    except Exception:
        continue

coef_df = pd.DataFrame(animal_coefs)
print(f"  Fitted GLMs for {len(coef_df)} animals")

# ══════════════════════════════════════════════════════════════════════
# FIGURE 2: Per-animal GLM coefficients
# ══════════════════════════════════════════════════════════════════════
print("\n--- Figure 2: Per-Animal Coefficients ---")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for ax, feat in zip(axes.ravel(), features_per_animal):
    geno_colors = {'+': '#2196F3', '+/-': '#FF9800', '-/-': '#F44336',
                   '-': '#F44336', 'B6': '#2196F3'}

    for geno in sorted(coef_df['genotype'].dropna().unique()):
        gdata = coef_df[coef_df['genotype'] == geno]
        color = geno_colors.get(str(geno).strip(), '#999999')
        ax.scatter(gdata['accuracy'] * 100, gdata[feat],
                   color=color, s=40, label=f'{geno}',
                   edgecolors='black', linewidth=0.5, alpha=0.7)

    ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('Mean Accuracy (%)', fontsize=10)
    ax.set_ylabel(f'GLM Coefficient: {feat}', fontsize=10)
    ax.set_title(f'{feat}', fontsize=12)
    ax.legend(fontsize=8)

fig.suptitle('Per-Animal GLM Coefficients vs Accuracy', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURE_DIR / 'fig13_per_animal_glm.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig13_per_animal_glm.png")

# ══════════════════════════════════════════════════════════════════════
# FIGURE 3: Coefficient distributions by genotype
# ══════════════════════════════════════════════════════════════════════
print("\n--- Figure 3: Coefficient Distributions ---")

fig, axes = plt.subplots(1, 4, figsize=(18, 5))

for ax, feat in zip(axes, features_per_animal):
    genotypes = sorted(coef_df['genotype'].dropna().unique())
    plot_data = coef_df[coef_df['genotype'].isin(genotypes)]

    sns.boxplot(data=plot_data, x='genotype', y=feat, ax=ax,
                palette='Set2', showfliers=False, order=genotypes)
    sns.stripplot(data=plot_data, x='genotype', y=feat, ax=ax,
                  color='black', alpha=0.3, size=4, order=genotypes)
    ax.axhline(0, color='red', linestyle='--', alpha=0.5)
    ax.set_title(feat, fontsize=12)
    ax.set_xlabel('Genotype')
    ax.set_ylabel('Coefficient')

fig.suptitle('GLM Coefficient Distributions by Genotype', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURE_DIR / 'fig14_coef_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig14_coef_distributions.png")

# ══════════════════════════════════════════════════════════════════════
# FIGURE 4: Predicted probability curves
# ══════════════════════════════════════════════════════════════════════
print("\n--- Figure 4: GLM Predicted Probabilities ---")

# Refit the full model for prediction
lr_full_fit = LogisticRegression(max_iter=1000)
lr_full_fit.fit(X_full_scaled, y_full)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Effect of training day
ax = axes[0]
day_range = np.linspace(model_df.loc[valid_mask3, 'day'].min(),
                        model_df.loc[valid_mask3, 'day'].max(), 100)
X_pred = np.zeros((100, len(features_full)))
X_pred[:, 0] = day_range
# Set other features to their means (already scaled, so 0)

X_pred_scaled = scaler3.transform(
    np.column_stack([day_range] + [np.full(100, model_df.loc[valid_mask3, f].mean())
                                    for f in features_full[1:]]))
probs = lr_full_fit.predict_proba(X_pred_scaled)[:, 1]
ax.plot(day_range, probs * 100, 'b-', linewidth=2)
ax.axhline(50, color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel('Training Day')
ax.set_ylabel('P(Correct) %')
ax.set_title('Effect of Training Day')

# Effect of previous outcome
ax = axes[1]
for prev, label, color in [(0, 'After Error', 'red'), (1, 'After Correct', 'green')]:
    day_range2 = np.linspace(model_df.loc[valid_mask3, 'day'].min(),
                             model_df.loc[valid_mask3, 'day'].max(), 100)
    pred_data = pd.DataFrame({f: np.full(100, model_df.loc[valid_mask3, f].mean())
                              for f in features_full})
    pred_data['day'] = day_range2
    pred_data['prev_correct'] = prev
    X_pred2 = scaler3.transform(pred_data.values)
    probs2 = lr_full_fit.predict_proba(X_pred2)[:, 1]
    ax.plot(day_range2, probs2 * 100, color=color, linewidth=2, label=label)

ax.axhline(50, color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel('Training Day')
ax.set_ylabel('P(Correct) %')
ax.set_title('Effect of Previous Outcome')
ax.legend()

# Effect of session progress
ax = axes[2]
progress_range = np.linspace(0, 1, 100)
pred_data3 = pd.DataFrame({f: np.full(100, model_df.loc[valid_mask3, f].mean())
                            for f in features_full})
pred_data3['session_progress'] = progress_range
X_pred3 = scaler3.transform(pred_data3.values)
probs3 = lr_full_fit.predict_proba(X_pred3)[:, 1]
ax.plot(progress_range * 30, probs3 * 100, 'purple', linewidth=2)
ax.axhline(50, color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel('Trial Position in Session')
ax.set_ylabel('P(Correct) %')
ax.set_title('Effect of Session Progress')

fig.suptitle('GLM Predicted Probabilities', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURE_DIR / 'fig15_glm_predictions.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig15_glm_predictions.png")

# ══════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("GLM ANALYSIS SUMMARY")
print("="*60)
print(f"\nModel comparison (5-fold CV accuracy):")
print(f"  Basic (day + trial pos):      {cv_scores.mean():.4f}")
print(f"  Strategy (+ prev outcome):    {cv_strat.mean():.4f}")
print(f"  Full (+ experience + side):   {cv_full.mean():.4f}")
print(f"\nAIC comparison:")
print(f"  Basic:    {logit_basic.aic:.1f}")
print(f"  Strategy: {logit_strat.aic:.1f}")
print(f"  Full:     {logit_full.aic:.1f}")
print(f"\nKey findings from Full model:")
for i, feat in enumerate(['Intercept'] + features_full):
    coef = logit_full.params[i]
    pval = logit_full.pvalues[i]
    sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''
    print(f"  {feat:25s}: {coef:+.4f} (p={pval:.4f}) {sig}")

print(f"\nPer-animal GLMs fitted: {len(coef_df)}")
print(f"  Mean accuracy: {coef_df['accuracy'].mean()*100:.1f}%")
print(f"  Accuracy range: {coef_df['accuracy'].min()*100:.1f}% - {coef_df['accuracy'].max()*100:.1f}%")

print("\n--- GLM Analysis Complete ---")
