# ============================================================
# HAR project: "psychology-methods style" pipeline
# Revised: use sklearn FactorAnalysis for stable FA scores
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.linalg import inv
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import FactorAnalysis, FastICA
from sklearn.linear_model import LinearRegression

from scipy.stats import skew, kurtosis

try:
    from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity, calculate_kmo
    HAVE_FA_HELPERS = True
except Exception:
    HAVE_FA_HELPERS = False
# ------------------------------------------------------------
# 0) Load data
# ------------------------------------------------------------
df = pd.read_csv("har_data.csv")

if "activity" not in df.columns:
    raise ValueError("Expected a column named 'activity'.")

y = df["activity"]
X = df.drop(columns=["activity"])

print("=" * 90)
print("HAR: PSYCHOLOGY-STYLE MULTIVARIATE PIPELINE (REVISED FA)")
print("=" * 90)
print(f"n = {X.shape[0]}")
print(f"p = {X.shape[1]}")
print(f"Activities = {y.nunique()}")
print("\nActivity counts:")
print(y.value_counts())

# ------------------------------------------------------------
# 1) Define feature blocks
# ------------------------------------------------------------
accel_cols = [
    c for c in X.columns
    if ("BodyAcc" in c) and ("Gyro" not in c) and ("Gravity" not in c)
]

gyro_cols = [c for c in X.columns if "Gyro" in c]
gravity_cols = [c for c in X.columns if "GravityAcc" in c]

accel_mag_cols = [
    c for c in X.columns
    if ("BodyAccMag" in c) or ("BodyAccJerkMag" in c)
]
gyro_mag_cols = [
    c for c in X.columns
    if ("BodyGyroMag" in c) or ("BodyGyroJerkMag" in c)
]

print("\n" + "=" * 90)
print("1) FEATURE BLOCKS")
print("=" * 90)
print(f"Acceleration-related features ({len(accel_cols)}):")
print(accel_cols)

print(f"\nGyroscope-related features ({len(gyro_cols)}):")
print(gyro_cols)

print(f"\nGravity-related features ({len(gravity_cols)}):")
print(gravity_cols)

print(f"\nAcceleration magnitude composite features ({len(accel_mag_cols)}):")
print(accel_mag_cols)

print(f"\nGyroscope magnitude composite features ({len(gyro_mag_cols)}):")
print(gyro_mag_cols)

# ------------------------------------------------------------
# 2) CCA: acceleration block vs gyroscope block
# ------------------------------------------------------------
print("\n" + "=" * 90)
print("2) CCA: ACCELERATION BLOCK vs GYROSCOPE BLOCK")
print("=" * 90)

X_block = X[accel_cols].to_numpy()
Y_block = X[gyro_cols].to_numpy()

XY = np.hstack([X_block, Y_block])
S = np.cov(XY, rowvar=False)

p_x = X_block.shape[1]
p_y = Y_block.shape[1]

S_xx = S[:p_x, :p_x]
S_xy = S[:p_x, p_x:p_x+p_y]
S_yx = S[p_x:p_x+p_y, :p_x]
S_yy = S[p_x:p_x+p_y, p_x:p_x+p_y]

M = inv(S_xx) @ S_xy @ inv(S_yy) @ S_yx
eigvals = np.linalg.eigvals(M)
eigvals = np.real(eigvals)
eigvals = np.clip(eigvals, 0, None)

canonical_corrs = np.sqrt(np.sort(eigvals)[::-1])

print("Canonical correlations:")
print(np.round(canonical_corrs, 4))
print(f"\nFirst canonical correlation r1 = {canonical_corrs[0]:.4f}")

# ------------------------------------------------------------
# 3) Participation Ratio
# ------------------------------------------------------------
print("\n" + "=" * 90)
print("3) PARTICIPATION RATIO OF CANONICAL CORRELATIONS")
print("=" * 90)

r = canonical_corrs
pr = (np.sum(r**2)**2) / np.sum(r**4)

print(f"Participation Ratio = {pr:.4f}")

# ------------------------------------------------------------
# 4) Multivariate regression: predict gyro from accel
# ------------------------------------------------------------
print("\n" + "=" * 90)
print("4) MULTIVARIATE REGRESSION: PREDICT GYRO FROM ACCEL")
print("=" * 90)

reg = LinearRegression()
reg.fit(X_block, Y_block)
Y_hat = reg.predict(X_block)

ss_res = np.sum((Y_block - Y_hat)**2, axis=0)
ss_tot = np.sum((Y_block - Y_block.mean(axis=0))**2, axis=0)
r2_per_gyro = 1 - ss_res / ss_tot

r2_table = pd.DataFrame({
    "GyroFeature": gyro_cols,
    "R2": r2_per_gyro
}).sort_values("R2", ascending=False)

print("R^2 for predicting each gyroscope-related feature from acceleration-related features:")
print(r2_table.round(4).to_string(index=False))

best_item = r2_table.iloc[0]["GyroFeature"]
best_r2 = r2_table.iloc[0]["R2"]

print(f"\nBest-predicted gyroscope feature: {best_item}")
print(f"Highest R^2 = {best_r2:.4f}")

# ------------------------------------------------------------
# 5) Parallel Analysis on all 33 features
# ------------------------------------------------------------
print("\n" + "=" * 90)
print("5) PARALLEL ANALYSIS ON ALL 33 FEATURES")
print("=" * 90)

X_all = X.to_numpy()
n, p = X_all.shape

obs_corr = np.corrcoef(X_all, rowvar=False)
obs_eigs = np.linalg.eigvalsh(obs_corr)
obs_eigs = np.sort(obs_eigs)[::-1]

np.random.seed(437)
n_sims = 1000
rand_eigs = np.zeros((n_sims, p))

for i in range(n_sims):
    X_rand = np.random.normal(size=(n, p))
    R_rand = np.corrcoef(X_rand, rowvar=False)
    eigs_rand = np.linalg.eigvalsh(R_rand)
    rand_eigs[i, :] = np.sort(eigs_rand)[::-1]

thresholds = np.percentile(rand_eigs, 95, axis=0)
n_factors_pa = np.sum(obs_eigs > thresholds)

pa_table = pd.DataFrame({
    "Component": [f"C{i}" for i in range(1, p+1)],
    "ObservedEigenvalue": obs_eigs,
    "PA_95_Threshold": thresholds,
    "ExceedsThreshold": obs_eigs > thresholds
})

print(pa_table.head(12).round(4).to_string(index=False))
print(f"\nParallel analysis suggests retaining {n_factors_pa} factors/components.")

# ------------------------------------------------------------
# 6) Revised FA with sklearn FactorAnalysis
# ------------------------------------------------------------
print("\n" + "=" * 90)
print("6) FACTOR ANALYSIS (SKLEARN ML + VARIMAX)")
print("=" * 90)

n_factors = min(max(int(n_factors_pa), 3), 6)
print(f"Using n_factors = {n_factors} for FA inspection.")

# Standardize before FA
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)

# ------------------------------------------------------------
# EXTRA A) Assumption / suitability checks
# ------------------------------------------------------------
print("\n" + "=" * 90)
print("A) ASSUMPTION / SUITABILITY CHECKS")
print("=" * 90)

print(f"n/p ratio = {X.shape[0] / X.shape[1]:.2f}")

# Correlation summary
corr_full = X.corr()
upper = corr_full.abs().where(np.triu(np.ones(corr_full.shape), k=1).astype(bool))
corr_pairs = upper.stack()

print(f"\nMean absolute correlation = {corr_pairs.mean():.4f}")
print(f"Median absolute correlation = {corr_pairs.median():.4f}")
print(f"Number of pairs with |r| > 0.80 = {(corr_pairs > 0.80).sum()}")
print(f"Number of pairs with |r| > 0.90 = {(corr_pairs > 0.90).sum()}")

corr_det = np.linalg.det(corr_full.values)
print(f"Determinant of correlation matrix = {corr_det:.4e}")

# Feature-wise skewness / kurtosis
skew_vals = X.apply(lambda col: skew(col, bias=False), axis=0)
kurt_vals = X.apply(lambda col: kurtosis(col, fisher=True, bias=False), axis=0)

shape_summary = pd.DataFrame({
    "skewness": skew_vals,
    "excess_kurtosis": kurt_vals
})

print("\nFeature-wise shape summary:")
print(shape_summary.describe().round(4).to_string())

print(f"\nNumber of features with |skewness| > 1 = {(skew_vals.abs() > 1).sum()}")
print(f"Number of features with |excess kurtosis| > 1 = {(kurt_vals.abs() > 1).sum()}")

print("\nTop 5 features by absolute skewness:")
print(shape_summary.reindex(shape_summary["skewness"].abs().sort_values(ascending=False).index)
      .head(5).round(4).to_string())

print("\nTop 5 features by absolute excess kurtosis:")
print(shape_summary.reindex(shape_summary["excess_kurtosis"].abs().sort_values(ascending=False).index)
      .head(5).round(4).to_string())

# Bartlett + KMO
if HAVE_FA_HELPERS:
    chi2_bart, p_bart = calculate_bartlett_sphericity(X)
    kmo_all, kmo_model = calculate_kmo(X)

    print(f"\nBartlett's test chi-square = {chi2_bart:.4f}")
    print(f"Bartlett's test p-value    = {p_bart:.6g}")
    print(f"Overall KMO               = {kmo_model:.4f}")

    kmo_table = pd.DataFrame({
        "Feature": X.columns,
        "KMO": kmo_all
    }).sort_values("KMO")

    print("\nLowest 5 feature-wise KMO values:")
    print(kmo_table.head(5).round(4).to_string(index=False))
else:
    print("\nBartlett/KMO helpers unavailable; skipping those checks.")

fa = FactorAnalysis(
    n_components=n_factors,
    rotation="varimax",
    random_state=437
)

fa_scores = fa.fit_transform(X_scaled)   # stable factor scores

# sklearn FA stores components_ as (n_factors, n_features)
# transpose to get loadings-like matrix: features x factors
loadings = pd.DataFrame(
    fa.components_.T,
    index=X.columns,
    columns=[f"Factor{i}" for i in range(1, n_factors + 1)]
)

print("\nTop 10 absolute loadings on Factor 1:")
f1_abs = loadings["Factor1"].abs().sort_values(ascending=False).head(10)
print(pd.DataFrame({"loading": loadings.loc[f1_abs.index, "Factor1"]}).round(4).to_string())

top_f1_item = f1_abs.idxmax()
top_f1_loading = loadings.loc[top_f1_item, "Factor1"]

print(f"\nFeature with highest absolute loading on Factor 1: {top_f1_item}")
print(f"Loading on Factor 1 = {top_f1_loading:.4f}")

print("\nTop 8 features for each factor:")
for factor in loadings.columns:
    print(f"\n{factor}")
    idx = loadings[factor].abs().sort_values(ascending=False).head(8).index
    print(loadings.loc[idx, [factor]].round(4).to_string())

# ------------------------------------------------------------
# 7) Approximate uniqueness / communality for sklearn FA
# ------------------------------------------------------------
print("\n" + "=" * 90)
print("7) UNIQUENESS / COMMUNALITY (APPROX. FROM SKLEARN FA)")
print("=" * 90)

# Since data are standardized, total variance per variable is about 1
# noise_variance_ acts like uniqueness
uniquenesses = pd.Series(fa.noise_variance_, index=X.columns)

# approximate communality = 1 - uniqueness
communalities = 1 - uniquenesses

uniq_table = pd.DataFrame({
    "Communality": communalities,
    "Uniqueness": uniquenesses
}).sort_values("Uniqueness", ascending=False)

print("Top 10 highest uniqueness features:")
print(uniq_table.head(10).round(4).to_string())

worst_item = uniquenesses.idxmax()
worst_uniqueness = uniquenesses.max()

print(f"\nHighest uniqueness feature: {worst_item}")
print(f"Uniqueness = {worst_uniqueness:.4f}")

print(f"\nAverage communality = {communalities.mean():.4f}")
print(f"Median communality  = {communalities.median():.4f}")
print(f"Average uniqueness  = {uniquenesses.mean():.4f}")
print(f"Median uniqueness   = {uniquenesses.median():.4f}")

print(f"\nNumber of variables with communality < 0.30 = {(communalities < 0.30).sum()}")
print(f"Number of variables with uniqueness > 0.70 = {(uniquenesses > 0.70).sum()}")

# ------------------------------------------------------------
# 8) Loading heatmap
# ------------------------------------------------------------
print("\n" + "=" * 90)
print("8) LOADING HEATMAP")
print("=" * 90)

plt.figure(figsize=(8, 10))
sns.heatmap(
    loadings,
    cmap="coolwarm",
    center=0,
    annot=False,
    linewidths=0.4,
    cbar_kws={"label": "Loading"}
)
plt.title(f"Varimax-Rotated FA Loadings ({n_factors} factors)")
plt.xlabel("Factors")
plt.ylabel("Features")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 9) FA vs ICA comparison
# ------------------------------------------------------------
print("\n" + "=" * 90)
print("9) FA vs ICA COMPARISON")
print("=" * 90)

ica = FastICA(n_components=n_factors, random_state=437, max_iter=2000)
ica_sources = ica.fit_transform(X_scaled)

abs_corr = np.zeros((n_factors, n_factors))

for i in range(n_factors):
    for j in range(n_factors):
        rij = np.corrcoef(fa_scores[:, i], ica_sources[:, j])[0, 1]
        abs_corr[i, j] = abs(rij)

abs_corr_df = pd.DataFrame(
    abs_corr,
    index=[f"FA{i}" for i in range(1, n_factors + 1)],
    columns=[f"IC{j}" for j in range(1, n_factors + 1)]
)

print("Absolute correlation matrix |Corr(FA_i, IC_j)|:")
print(abs_corr_df.round(4).to_string())

max_entry = abs_corr_df.to_numpy().max()
print(f"\nLargest absolute FA–ICA correlation = {max_entry:.4f}")

# ------------------------------------------------------------
# 10) Factor 1 / IC1 vs acceleration composite
# ------------------------------------------------------------
print("\n" + "=" * 90)
print("10) FACTOR / IC vs COMPOSITE SCORE ANALOG")
print("=" * 90)

if len(accel_mag_cols) >= 2:
    accel_composite = X[accel_mag_cols].mean(axis=1).to_numpy()
else:
    accel_composite = X[accel_cols].mean(axis=1).to_numpy()

factor1_scores = fa_scores[:, 0]
ic1_scores = ica_sources[:, 0]

r_f1_acc = np.corrcoef(factor1_scores, accel_composite)[0, 1]
r_ic1_acc = abs(np.corrcoef(ic1_scores, accel_composite)[0, 1])

print("Acceleration composite features used:")
print(accel_mag_cols if len(accel_mag_cols) >= 2 else accel_cols)

print(f"\nCorr(Factor1, AccelerationComposite) = {r_f1_acc:.4f}")
print(f"|Corr(IC1, AccelerationComposite)|  = {r_ic1_acc:.4f}")

# ------------------------------------------------------------
# 11) Activity centroids in FA / ICA space
# ------------------------------------------------------------
print("\n" + "=" * 90)
print("11) ACTIVITY CENTROIDS IN LATENT SPACES")
print("=" * 90)

fa_scores_df = pd.DataFrame(fa_scores, columns=[f"Factor{i}" for i in range(1, n_factors + 1)])
fa_scores_df["activity"] = y

ica_scores_df = pd.DataFrame(ica_sources, columns=[f"IC{i}" for i in range(1, n_factors + 1)])
ica_scores_df["activity"] = y

print("FA factor-score centroids by activity:")
print(fa_scores_df.groupby("activity").mean().round(4).to_string())

print("\nICA score centroids by activity:")
print(ica_scores_df.groupby("activity").mean().round(4).to_string())

# ------------------------------------------------------------
# 12) Quick separation check: first two dimensions
# ------------------------------------------------------------
print("\n" + "=" * 90)
print("12) QUICK SEPARATION CHECK: FIRST TWO LATENT DIMENSIONS")
print("=" * 90)

fa_centroids_2d = fa_scores_df.groupby("activity")[["Factor1", "Factor2"]].mean()
ica_cols_2d = [c for c in ica_scores_df.columns if c.startswith("IC")][:2]
ica_centroids_2d = ica_scores_df.groupby("activity")[ica_cols_2d].mean()

print("FA 2D centroids:")
print(fa_centroids_2d.round(4).to_string())

print("\nICA 2D centroids:")
print(ica_centroids_2d.round(4).to_string())

# ------------------------------------------------------------
# 13) Optional scatterplots
# ------------------------------------------------------------
print("\n" + "=" * 90)
print("13) OPTIONAL SCATTERPLOTS")
print("=" * 90)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.scatterplot(
    data=fa_scores_df.sample(min(3000, len(fa_scores_df)), random_state=437),
    x="Factor1", y="Factor2", hue="activity", alpha=0.5, ax=axes[0], s=20
)
axes[0].set_title("FA scores: Factor1 vs Factor2")

sns.scatterplot(
    data=ica_scores_df.sample(min(3000, len(ica_scores_df)), random_state=437),
    x=ica_cols_2d[0], y=ica_cols_2d[1], hue="activity", alpha=0.5, ax=axes[1], s=20
)
axes[1].set_title("ICA scores: IC1 vs IC2")

plt.tight_layout()
plt.show()

print("\nDONE.")

import os
import zipfile
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.linalg import inv
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, FactorAnalysis, FastICA
from sklearn.linear_model import LinearRegression

# ------------------------------------------------------------
# Settings
# ------------------------------------------------------------
FIG_DIR = "har_report_figures"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams["figure.dpi"] = 160
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.size"] = 11
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 11

# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------
df = pd.read_csv("har_data.csv")

if "activity" not in df.columns:
    raise ValueError("Expected a column named 'activity'.")

y = df["activity"]
X = df.drop(columns=["activity"])

# ------------------------------------------------------------
# Define feature blocks
# ------------------------------------------------------------
accel_cols = [
    c for c in X.columns
    if ("BodyAcc" in c) and ("Gyro" not in c) and ("Gravity" not in c)
]

gyro_cols = [c for c in X.columns if "Gyro" in c]
gravity_cols = [c for c in X.columns if "GravityAcc" in c]

accel_mag_cols = [
    c for c in X.columns
    if ("BodyAccMag" in c) or ("BodyAccJerkMag" in c)
]

gyro_mag_cols = [
    c for c in X.columns
    if ("BodyGyroMag" in c) or ("BodyGyroJerkMag" in c)
]

# ------------------------------------------------------------
# Standardize data
# ------------------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ------------------------------------------------------------
# 1) Class distribution
# ------------------------------------------------------------
plt.figure(figsize=(8, 5))
order = y.value_counts().index
sns.countplot(data=df, x="activity", order=order)
plt.title("Activity Class Distribution")
plt.xlabel("Activity")
plt.ylabel("Count")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "01_class_distribution.png"))
plt.close()

# ------------------------------------------------------------
# 2) Correlation heatmap
# ------------------------------------------------------------
corr = X.corr()

plt.figure(figsize=(12, 10))
sns.heatmap(corr, cmap="coolwarm", center=0, cbar_kws={"label": "Correlation"})
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "02_correlation_heatmap.png"))
plt.close()

# ------------------------------------------------------------
# 3) PCA scree plot + cumulative variance
# ------------------------------------------------------------
pca = PCA()
X_pca = pca.fit_transform(X_scaled)

explained = pca.explained_variance_ratio_
cum_explained = np.cumsum(explained)

fig, ax1 = plt.subplots(figsize=(8, 5))
ax1.plot(range(1, len(explained) + 1), explained, marker="o")
ax1.set_xlabel("Principal Component")
ax1.set_ylabel("Explained Variance Ratio")
ax1.set_title("PCA Scree Plot and Cumulative Variance")

ax2 = ax1.twinx()
ax2.plot(range(1, len(cum_explained) + 1), cum_explained, marker="s")
ax2.set_ylabel("Cumulative Variance")

fig.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "03_pca_scree_cumulative.png"))
plt.close()

# ------------------------------------------------------------
# 4) PCA scores scatterplot
# ------------------------------------------------------------
pca_scores_df = pd.DataFrame({
    "PC1": X_pca[:, 0],
    "PC2": X_pca[:, 1],
    "activity": y
})

plt.figure(figsize=(8, 6))
sample_df = pca_scores_df.sample(min(3000, len(pca_scores_df)), random_state=437)
sns.scatterplot(data=sample_df, x="PC1", y="PC2", hue="activity", alpha=0.55, s=20)
plt.title("PCA Scores: PC1 vs PC2")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "04_pca_scores_scatter.png"))
plt.close()

# ------------------------------------------------------------
# 5) CCA canonical correlations
# ------------------------------------------------------------
X_block = X[accel_cols].to_numpy()
Y_block = X[gyro_cols].to_numpy()

XY = np.hstack([X_block, Y_block])
S = np.cov(XY, rowvar=False)

p_x = X_block.shape[1]
p_y = Y_block.shape[1]

S_xx = S[:p_x, :p_x]
S_xy = S[:p_x, p_x:p_x+p_y]
S_yx = S[p_x:p_x+p_y, :p_x]
S_yy = S[p_x:p_x+p_y, p_x:p_x+p_y]

M = inv(S_xx) @ S_xy @ inv(S_yy) @ S_yx
eigvals = np.linalg.eigvals(M)
eigvals = np.real(eigvals)
eigvals = np.clip(eigvals, 0, None)
canonical_corrs = np.sqrt(np.sort(eigvals)[::-1])

plt.figure(figsize=(8, 5))
plt.plot(range(1, len(canonical_corrs) + 1), canonical_corrs, marker="o")
plt.title("Canonical Correlations: Acceleration vs Gyroscope Blocks")
plt.xlabel("Canonical Dimension")
plt.ylabel("Canonical Correlation")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "05_cca_canonical_correlations.png"))
plt.close()

# ------------------------------------------------------------
# 6) Multivariate regression R^2 bar chart
# ------------------------------------------------------------
reg = LinearRegression()
reg.fit(X_block, Y_block)
Y_hat = reg.predict(X_block)

ss_res = np.sum((Y_block - Y_hat) ** 2, axis=0)
ss_tot = np.sum((Y_block - Y_block.mean(axis=0)) ** 2, axis=0)
r2_per_gyro = 1 - ss_res / ss_tot

r2_table = pd.DataFrame({
    "GyroFeature": gyro_cols,
    "R2": r2_per_gyro
}).sort_values("R2", ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(data=r2_table, x="R2", y="GyroFeature")
plt.title("R² for Predicting Gyroscope Features from Acceleration Features")
plt.xlabel("R²")
plt.ylabel("Gyroscope Feature")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "06_multivariate_regression_r2_bar.png"))
plt.close()

# ------------------------------------------------------------
# 7) Parallel analysis
# ------------------------------------------------------------
X_all = X.to_numpy()
n, p = X_all.shape

obs_corr = np.corrcoef(X_all, rowvar=False)
obs_eigs = np.linalg.eigvalsh(obs_corr)
obs_eigs = np.sort(obs_eigs)[::-1]

np.random.seed(437)
n_sims = 1000
rand_eigs = np.zeros((n_sims, p))

for i in range(n_sims):
    X_rand = np.random.normal(size=(n, p))
    R_rand = np.corrcoef(X_rand, rowvar=False)
    eigs_rand = np.linalg.eigvalsh(R_rand)
    rand_eigs[i, :] = np.sort(eigs_rand)[::-1]

thresholds = np.percentile(rand_eigs, 95, axis=0)

plt.figure(figsize=(8, 5))
plt.plot(range(1, p + 1), obs_eigs, marker="o", label="Observed eigenvalues")
plt.plot(range(1, p + 1), thresholds, marker="s", label="95th percentile random threshold")
plt.title("Parallel Analysis")
plt.xlabel("Component")
plt.ylabel("Eigenvalue")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "07_parallel_analysis.png"))
plt.close()

# ------------------------------------------------------------
# 8) FA with sklearn
# ------------------------------------------------------------
n_factors_pa = int(np.sum(obs_eigs > thresholds))
n_factors = min(max(n_factors_pa, 3), 6)

fa = FactorAnalysis(
    n_components=n_factors,
    rotation="varimax",
    random_state=437
)

fa_scores = fa.fit_transform(X_scaled)

loadings = pd.DataFrame(
    fa.components_.T,
    index=X.columns,
    columns=[f"Factor{i}" for i in range(1, n_factors + 1)]
)

plt.figure(figsize=(8, 10))
sns.heatmap(
    loadings,
    cmap="coolwarm",
    center=0,
    linewidths=0.4,
    cbar_kws={"label": "Loading"}
)
plt.title(f"FA Loadings Heatmap ({n_factors} Factors, Varimax)")
plt.xlabel("Factors")
plt.ylabel("Features")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "08_fa_loadings_heatmap.png"))
plt.close()

# ------------------------------------------------------------
# 9) FA centroids heatmap
# ------------------------------------------------------------
fa_scores_df = pd.DataFrame(
    fa_scores,
    columns=[f"Factor{i}" for i in range(1, n_factors + 1)]
)
fa_scores_df["activity"] = y

fa_centroids = fa_scores_df.groupby("activity").mean()

plt.figure(figsize=(8, 4.8))
sns.heatmap(
    fa_centroids,
    cmap="coolwarm",
    center=0,
    annot=True,
    fmt=".2f",
    cbar_kws={"label": "Mean Factor Score"}
)
plt.title("Activity Centroids in FA Space")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "09_fa_activity_centroids_heatmap.png"))
plt.close()

# ------------------------------------------------------------
# 10) ICA
# ------------------------------------------------------------
ica = FastICA(n_components=n_factors, random_state=437, max_iter=2000)
ica_sources = ica.fit_transform(X_scaled)

ica_scores_df = pd.DataFrame(
    ica_sources,
    columns=[f"IC{i}" for i in range(1, n_factors + 1)]
)
ica_scores_df["activity"] = y

# ICA scatter
plt.figure(figsize=(8, 6))
sample_ica = ica_scores_df.sample(min(3000, len(ica_scores_df)), random_state=437)
sns.scatterplot(data=sample_ica, x="IC1", y="IC2", hue="activity", alpha=0.55, s=20)
plt.title("ICA Scores: IC1 vs IC2")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "10_ica_scores_scatter.png"))
plt.close()

# ICA centroids heatmap
ica_centroids = ica_scores_df.groupby("activity").mean()

plt.figure(figsize=(8, 4.8))
sns.heatmap(
    ica_centroids,
    cmap="coolwarm",
    center=0,
    annot=True,
    fmt=".2f",
    cbar_kws={"label": "Mean ICA Score"}
)
plt.title("Activity Centroids in ICA Space")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "11_ica_activity_centroids_heatmap.png"))
plt.close()

# ------------------------------------------------------------
# 11) FA vs ICA correlation heatmap
# ------------------------------------------------------------
abs_corr = np.zeros((n_factors, n_factors))
for i in range(n_factors):
    for j in range(n_factors):
        abs_corr[i, j] = abs(np.corrcoef(fa_scores[:, i], ica_sources[:, j])[0, 1])

abs_corr_df = pd.DataFrame(
    abs_corr,
    index=[f"FA{i}" for i in range(1, n_factors + 1)],
    columns=[f"IC{j}" for j in range(1, n_factors + 1)]
)

plt.figure(figsize=(6, 5))
sns.heatmap(
    abs_corr_df,
    cmap="viridis",
    annot=True,
    fmt=".2f",
    cbar_kws={"label": "|Correlation|"}
)
plt.title("Absolute Correlation Between FA Factors and ICA Components")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "12_fa_ica_abs_correlation_heatmap.png"))
plt.close()


# ------------------------------------------------------------
# EXTRA B) Robustness / sensitivity checks
# ------------------------------------------------------------
print("\n" + "=" * 90)
print("B) ROBUSTNESS / SENSITIVITY CHECKS")
print("=" * 90)

# 1. 5-factor vs 6-factor comparison (or n_factors-1 vs n_factors)
alt_factors = max(3, n_factors - 1)

fa_alt = FactorAnalysis(
    n_components=alt_factors,
    rotation="varimax",
    random_state=437
)
fa_alt.fit(X_scaled)

loadings_alt = pd.DataFrame(
    fa_alt.components_.T,
    index=X.columns,
    columns=[f"AltFactor{i}" for i in range(1, alt_factors + 1)]
)

f1_vs_alt = max(
    abs(np.corrcoef(loadings["Factor1"], loadings_alt[col])[0, 1])
    for col in loadings_alt.columns
)

print(f"|Corr(Factor1 loading vector: {n_factors} vs {alt_factors} factors)| = {f1_vs_alt:.4f}")

# 2. Unrotated vs varimax comparison
fa_unrot = FactorAnalysis(
    n_components=n_factors,
    rotation=None,
    random_state=437
)
fa_unrot.fit(X_scaled)

loadings_unrot = pd.DataFrame(
    fa_unrot.components_.T,
    index=X.columns,
    columns=[f"UnrotFactor{i}" for i in range(1, n_factors + 1)]
)

f1_rot_vs_unrot = max(
    abs(np.corrcoef(loadings["Factor1"], loadings_unrot[col])[0, 1])
    for col in loadings_unrot.columns
)

mean_max_abs_loading_rot = loadings.abs().max(axis=1).mean()
mean_max_abs_loading_unrot = loadings_unrot.abs().max(axis=1).mean()

print(f"Best |corr| between rotated Factor1 and any unrotated factor = {f1_rot_vs_unrot:.4f}")
print(f"Mean max abs loading per variable (unrotated) = {mean_max_abs_loading_unrot:.4f}")
print(f"Mean max abs loading per variable (varimax)   = {mean_max_abs_loading_rot:.4f}")

# 3. Half-sample stability for FA
rng = np.random.default_rng(437)
half_idx = rng.choice(np.arange(len(X)), size=len(X) // 2, replace=False)

X_half = X.iloc[half_idx]
X_half_scaled = StandardScaler().fit_transform(X_half)

fa_half = FactorAnalysis(
    n_components=n_factors,
    rotation="varimax",
    random_state=437
)
fa_half.fit(X_half_scaled)

loadings_half = pd.DataFrame(
    fa_half.components_.T,
    index=X.columns,
    columns=[f"HalfFactor{i}" for i in range(1, n_factors + 1)]
)

fa1_half_match = max(
    abs(np.corrcoef(loadings["Factor1"], loadings_half[col])[0, 1])
    for col in loadings_half.columns
)

print(f"\nHalf-sample stability: best |corr| for Factor1 loading vector = {fa1_half_match:.4f}")

if n_factors >= 5:
    fa5_half_match = max(
        abs(np.corrcoef(loadings["Factor5"], loadings_half[col])[0, 1])
        for col in loadings_half.columns
    )
    print(f"Half-sample stability: best |corr| for Factor5 loading vector = {fa5_half_match:.4f}")

if n_factors >= 6:
    fa6_half_match = max(
        abs(np.corrcoef(loadings["Factor6"], loadings_half[col])[0, 1])
        for col in loadings_half.columns
    )
    print(f"Half-sample stability: best |corr| for Factor6 loading vector = {fa6_half_match:.4f}")

# 4. Half-sample stability for ICA (using mixing weights)
full_mixing = pd.DataFrame(
    ica.mixing_,
    index=X.columns,
    columns=[f"IC{i}" for i in range(1, n_factors + 1)]
)

ica_half = FastICA(n_components=n_factors, random_state=437, max_iter=2000)
ica_half.fit(X_half_scaled)

half_mixing = pd.DataFrame(
    ica_half.mixing_,
    index=X.columns,
    columns=[f"HalfIC{i}" for i in range(1, n_factors + 1)]
)

ic1_half_match = max(
    abs(np.corrcoef(full_mixing["IC1"], half_mixing[col])[0, 1])
    for col in half_mixing.columns
)

print(f"\nHalf-sample stability: best |corr| for IC1 mixing vector = {ic1_half_match:.4f}")

# ------------------------------------------------------------
# 12) IC1 by activity boxplot
# ------------------------------------------------------------
plt.figure(figsize=(8, 5))
sns.boxplot(data=ica_scores_df, x="activity", y="IC1", order=y.value_counts().index)
plt.title("IC1 Distribution by Activity")
plt.xlabel("Activity")
plt.ylabel("IC1 Score")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "13_ic1_by_activity_boxplot.png"))
plt.close()

# ------------------------------------------------------------
# 13) Save README with figure descriptions
# ------------------------------------------------------------
readme_text = """
HAR Report Figures
==================

01_class_distribution.png
    Class counts for the six activities.

02_correlation_heatmap.png
    Correlation matrix of the 33 HAR features.

03_pca_scree_cumulative.png
    PCA explained variance ratio and cumulative variance.

04_pca_scores_scatter.png
    Scatterplot of PC1 vs PC2, colored by activity.

05_cca_canonical_correlations.png
    Canonical correlations between acceleration and gyroscope feature blocks.

06_multivariate_regression_r2_bar.png
    R² values for predicting gyroscope features from acceleration features.

07_parallel_analysis.png
    Observed eigenvalues vs 95th percentile random thresholds.

08_fa_loadings_heatmap.png
    Heatmap of varimax-rotated FA loadings.

09_fa_activity_centroids_heatmap.png
    Average factor scores by activity.

10_ica_scores_scatter.png
    Scatterplot of IC1 vs IC2, colored by activity.

11_ica_activity_centroids_heatmap.png
    Average ICA scores by activity.

12_fa_ica_abs_correlation_heatmap.png
    Absolute correlation matrix between FA factors and ICA components.

13_ic1_by_activity_boxplot.png
    Boxplots of IC1 across activities.
"""

with open(os.path.join(FIG_DIR, "README.txt"), "w", encoding="utf-8") as f:
    f.write(readme_text.strip())

# ------------------------------------------------------------
# 14) Zip everything
# ------------------------------------------------------------
zip_path = "har_report_figures.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
    for fname in os.listdir(FIG_DIR):
        zipf.write(os.path.join(FIG_DIR, fname), arcname=fname)

print("=" * 80)
print("DONE.")
print(f"Saved figures in: {FIG_DIR}/")
print(f"Created zip file: {zip_path}")
print("=" * 80)