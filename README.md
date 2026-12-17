# STA437 projects

Two multivariate analysis projects from STA437 (Methods for Multivariate Data) at the University of Toronto, Winter 2026. Each folder has the report, the code that produces every figure and table, and the data.

## Students the labels miss: [`oulad-final/`](oulad-final/)

**Report:** [report.pdf](oulad-final/report.pdf), *From Behavioural Structure to Outcome Separation: A Post-hoc Multivariate Analysis of OULAD*

A study of 25,820 course registrations from the Open University Learning Analytics Dataset. Three questions:

1. Do the behavioural variables have a low-dimensional structure? PCA says yes: engagement intensity and assessment participation drive most of it.
2. Can final outcomes (Distinction, Pass, Fail, Withdrawn) be separated by a few interpretable directions? LDA, reported as an interpretable baseline rather than a classifier, because equal covariance fails badly (Box's M, p < 0.001).
3. Is there structure the official labels miss? A Gaussian mixture finds latent groups that mix Pass, Fail and Withdrawn students.

Outliers are checked with Mahalanobis distance and robust MCD estimates.

| File | |
|---|---|
| `analysis.ipynb` | Full analysis; writes `figures/` and `tables/` |
| `figures.ipynb` | Report figures and `report_tables/` |
| `oulad_data.csv` | Cleaned student-course table used in the course |

## Movement, posture, rotation: [`har-midterm/`](har-midterm/)

**Report:** [report.pdf](har-midterm/report.pdf), *Movement, Posture, and Rotation: A Latent Structure Analysis of HAR Data*

10,299 windows of smartphone sensor data (33 engineered features, six activities). The goal is latent structure, not classification. PCA, CCA, multivariate regression, factor analysis and ICA agree: one movement-intensity axis dominates, with posture (gravity orientation) and direction-specific rotation underneath. Acceleration and gyroscope features are strongly related but not redundant.

| File | |
|---|---|
| `har_pipeline.py` | Full pipeline; writes `har_report_figures/` |
| `analysis.ipynb` | Notebook version |
| `har_data.csv` | The 33-feature HAR table |

## Run

```bash
pip install numpy pandas scipy scikit-learn matplotlib seaborn factor_analyzer
cd har-midterm && python har_pipeline.py
```

Open the notebooks from inside their folder so the relative data paths resolve.

## Data

- OULAD: Kuzilek, J., Hlosta, M. & Zdrahal, Z. *Open University Learning Analytics dataset.* Scientific Data 4, 170171 (2017). CC BY 4.0.
- HAR: Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L. & Parra, X. *Human Activity Recognition Using Smartphones.* UCI Machine Learning Repository (2012). CC BY 4.0.
