# Project Progress

**Last updated:** 2027-01-01

## 1. Project Overview

This project explores whether visual categories can be decoded from multivoxel activity patterns in the ventral temporal (VT) cortex using the Haxby et al. (2001) fMRI dataset.

The central research question is:

> Can multivoxel activity patterns in the VT region identify which visual category a participant is viewing, and can this information generalize to an independent experimental run?

The current analysis focuses on **Subject 2**, using a predefined VT region of interest (ROI) containing 464 voxels.

This is an exploratory, single-subject analysis inspired by the original Haxby study. It is not intended to be a complete reproduction of the original paper.

## 2. Analysis Pipeline

The project has progressed through the following stages:

1. fMRI data inspection and ROI extraction
2. Exploratory signal analysis
3. Design matrix construction and GLM estimation
4. Cross-run beta-pattern correlation analysis
5. Cross-run visual category decoding with SVM
6. Experimental-design and temporal-position diagnostics
7. Within-run label permutation testing

The main analysis workflow is:

`fMRI → VT ROI signals → Design Matrix → GLM → Beta patterns → SVM → Permutation Test`

## 3. Completed Work

### 3.1 Data Exploration and ROI Extraction

**Status:** Completed

- Retrieved Subject 2 from the Haxby dataset using Nilearn.
- Inspected the functional images and experimental labels.
- Extracted the VT ROI time series using `NiftiMasker`.

Key dataset properties:

| Property                    | Value                |
| --------------------------- | -------------------- |
| Functional image shape      | `(40, 64, 64, 1452)` |
| TR                          | 2.5 seconds          |
| Number of runs              | 12                   |
| Volumes per run             | 121                  |
| Number of visual categories | 8                    |
| VT ROI voxels               | 464                  |
| Extracted signal matrix     | `(1452, 464)`        |

The extracted matrix contains 1,452 time points and 464 voxel features.

No NaN or infinite values were detected.

### 3.2 Exploratory Signal Analysis

**Status:** Completed

Calculated Percent Signal Change (PSC) using the mean signal within each run as the baseline:

\[
PSC(t)=\frac{S(t)-\overline{S}_{run}}{\overline{S}_{run}}\times100\%
\]

The resulting matrix has shape `(1452, 464)`.

This analysis was used to inspect temporal signal variations across voxels.

**Important limitation:** The baseline includes both task and rest periods, rather than pure resting-state measurements. PSC was used only for exploratory visualization; the subsequent GLM and classification analyses used beta estimates derived from the original signals.

### 3.3 Design Matrix and GLM

**Status:** Completed

Constructed a separate design matrix for each run using Nilearn's `make_first_level_design_matrix`.

Configuration:

- TR: 2.5 seconds
- HRF model: SPM
- Eight visual stimulus conditions
- Rest treated as an implicit baseline
- Constant term included
- No drift model

The GLM was fitted independently for each run:

\[
Y=X\beta+\varepsilon
\]

Where:

- \(X\) is the design matrix constructed from the experimental schedule and HRF model.
- \(Y\) is the measured BOLD signal.
- \(\beta\) represents the estimated response amplitude associated with each condition in each voxel.

Results:

| Output                        | Shape          |
| ----------------------------- | -------------- |
| Design matrix per run         | `(121, 9)`     |
| Condition beta matrix per run | `(8, 464)`     |
| Combined beta matrices        | `(12, 8, 464)` |

All 12 design matrices had full column rank (9/9), with no NaN or infinite values.

The resulting beta patterns were used as input features for subsequent decoding analyses.

### 3.4 Cross-Run Beta Pattern Correlations

**Status:** Completed

Calculated Pearson correlations between beta patterns from different runs.

Only cross-run comparisons were included.

- 66 unique run pairs
- 528 same-category cross-run comparisons
- 3,696 different-category cross-run comparisons

Results:

| Comparison                           | Mean correlation | Median |
| ------------------------------------ | ---------------: | -----: |
| Same category, different runs        |           0.1363 | 0.1525 |
| Different categories, different runs |           0.0724 | 0.0795 |

Same-category beta patterns showed higher average cross-run similarity than different-category patterns.

This provides an initial indication that category-related information may be represented in patterns that generalize across runs.

However, these descriptive correlations alone do not establish statistical significance or classification performance.

### 3.5 Cross-Run Visual Category Decoding

**Status:** Completed

Constructed the classification dataset from the beta estimates:

- \(X\): `(96, 464)` — 96 samples, each with 464 voxel features.
- \(y\): 96 visual category labels.
- Groups: the run associated with each sample.

Classifier:

`StandardScaler + LinearSVC(C=1)`

Evaluation:

- Leave-One-Run-Out cross-validation.
- 12 folds, with one complete run held out in each fold.
- 88 training samples and 8 test samples per fold.
- Feature scaling was fitted only on the training data within each fold.
- No hyperparameter tuning or feature selection was performed.

Results:

| Model                      |           Accuracy |
| -------------------------- | -----------------: |
| LinearSVC                  | **76.04% (73/96)** |
| Stratified DummyClassifier |     12.50% (12/96) |
| Theoretical chance level   |             12.50% |

The results suggest that the VT beta patterns contain visual category information that can generalize across runs for this participant.

This is a single-subject result and should not be interpreted as evidence of population-level effects.

### 3.6 Experimental Design and Temporal Structure Audit

**Status:** Completed

After obtaining the initial decoding result, a methodological question became important:

**Could temporal structure within each run contribute to the apparent classification performance?**

To investigate this, the experimental schedule was reconstructed from the available labels and run information.

Key observations:

- Each run contains eight visual stimulus blocks and nine rest blocks.
- Each visual category occurs once per run.
- Each stimulus block spans nine volumes.
- The 12 runs have 12 distinct category sequences.
- Across the 66 run pairs, the number of categories occupying the same ordinal position ranged from 0 to 4, with a mean of 1.11.
- Category frequencies across ordinal positions are not perfectly balanced. For example, `face` appeared first in five runs, while `scissors` appeared last in five runs.

The observed sequence diversity is consistent with variation in stimulus order across runs.

However, it does not establish that:

- Every possible permutation was allowed.
- All possible permutations were equally likely.
- Run orders were generated independently.
- Arbitrary within-run label permutations are valid under the original experimental randomization procedure.

The available dataset files do not provide the original randomization code or complete stimulus presentation logs.

Therefore, the exact randomization mechanism remains unverified.

### 3.7 Temporal-Position Decoding Diagnostic

**Status:** Completed

To investigate whether beta patterns contain information about stimulus-block position, an additional classification experiment was conducted.

The task was changed from predicting visual category to predicting the ordinal position of a stimulus block within its run (positions 1–8).

The same cross-run evaluation strategy was used:

- \(X\): `(96, 464)`
- \(y\): stimulus-block positions 1–8
- Classifier: `StandardScaler + LinearSVC(C=1)`
- Cross-validation: Leave-One-Run-Out
- 12 folds

Results:

| Metric                       | Result |
| ---------------------------- | -----: |
| Accuracy                     | 33.33% |
| Balanced accuracy            | 33.33% |
| Eight-class chance reference | 12.50% |

Performance varied across positions:

- Position 1 had the highest recall: 91.7% (11/12).
- Positions 4 and 6 had the lowest recall: 8.3% each.
- The average accuracy across runs was 33.3%.

A detailed error analysis found that the first position accounted for 11 of the 32 correct predictions.

An important confound was also identified: the category composition of the first position was not balanced. For example, `face` appeared first in five runs.

Consequently, the classifier may be exploiting a mixture of category-related and temporal-position-related information.

This diagnostic suggests that beta patterns may contain cross-run temporal-position information. It does not establish that temporal position explains the category decoding result, nor does it determine whether within-run label permutation is statistically valid.

No significance test was performed for this auxiliary classification experiment.

### 3.8 Within-Run Label Permutation Test

**Status:** Completed

The original cross-run category decoding accuracy was 76.04%.

To evaluate whether this performance could be explained by random category-label assignments under a specified permutation scheme, a Monte Carlo permutation test was conducted.

#### Permutation procedure

The beta feature matrix was kept unchanged.

For each permutation:

1. Category labels were independently shuffled within each run.
2. Each run retained exactly one sample for each of the eight categories.
3. Run membership and sample counts remained unchanged.
4. The complete 12-fold Leave-One-Run-Out classification pipeline was rerun.
5. Accuracy and balanced accuracy were recorded.

The classifier and evaluation procedure remained unchanged:

`StandardScaler + LinearSVC(C=1)`

A total of **10,000 permutations** were completed.

#### Results

| Statistic                                  |                 Result |
| ------------------------------------------ | ---------------------: |
| Observed accuracy                          |             **76.04%** |
| Permutation mean                           |                 12.50% |
| Permutation standard deviation             | 3.68 percentage points |
| Permutation median                         |                 12.50% |
| 95th percentile                            |                 18.75% |
| 99th percentile                            |                 21.88% |
| Maximum permutation accuracy               |                 31.25% |
| Number of permutations ≥ observed accuracy |                      0 |

The one-sided Monte Carlo p-value was calculated using the plus-one correction:

\[
p=\frac{1+\#(A*{\mathrm{perm}}\geq A*{\mathrm{obs}})}{1+B}
\]

With \(B=10,000\), the resulting empirical p-value was:

\[
p=\frac{1}{10001}\approx0.0001
\]

No permutation result reached the observed accuracy.

#### Computational verification

- All 10,000 permutation IDs (0–9,999) were completed.
- No duplicate or missing permutation IDs were found.
- Results were saved in 100 checkpoints.
- Checkpoint results were verified against the final summary.
- A serial-versus-parallel benchmark produced identical permutation labels and scores for the same 100 permutation IDs.

The test was implemented with four workers and checkpoint-based recovery.

#### Interpretation and limitation

Under the specified within-run label permutation scheme, the observed category decoding accuracy was substantially higher than the resulting permutation distribution.

This indicates a strong correspondence between the observed category labels and beta patterns relative to this particular permutation-based null distribution.

However, the test is conditional on the assumption that category labels are exchangeable within each run under the null hypothesis.

The original experimental randomization procedure has not been fully recovered, and the temporal-position diagnostic identified potentially relevant structure in the beta patterns.

Therefore, the empirical p-value should **not** be interpreted as an unconditional exact randomization test based on a verified reconstruction of the original experiment.

It is more accurately described as a Monte Carlo permutation test under an assumed within-run label exchangeability scheme.

## 4. Current Findings

The main findings so far are:

1. **Cross-run pattern similarity:** Beta patterns from the same visual category have higher average cross-run correlations than patterns from different categories.
2. **Cross-run category decoding:** A linear SVM achieved 76.04% accuracy in Leave-One-Run-Out evaluation.
3. **Temporal-position information:** A separate classifier achieved 33.33% accuracy when predicting stimulus-block position, suggesting that beta patterns may contain temporal-position-related information.
4. **Permutation results:** The observed category decoding accuracy was substantially higher than all 10,000 results generated under the specified within-run label permutation scheme.

Taken together, these results provide exploratory evidence that the VT ROI beta patterns contain information associated with visual categories for Subject 2.

The temporal structure and the assumptions underlying the permutation test remain important methodological considerations.

## 5. Current Limitations

Several limitations should be kept in mind when interpreting the results.

### Dataset and generalization

- Only Subject 2 has been analyzed.
- Results cannot be generalized to all participants or the population.
- The analysis focuses on a predefined VT ROI and does not characterize the whole brain.

### Experimental timing

- Stimulus onset and duration were reconstructed from volume labels and TR rather than verified against the original presentation logs.
- The available labels do not independently establish exact synchronization between stimulus presentation and image acquisition.
- The original randomization algorithm and its allowed permutations remain unknown.

### GLM assumptions

- A standard SPM HRF was used.
- Individual HRF differences were not estimated.
- The design matrix did not include an explicit drift model.

### Classification and statistical inference

- The SVM used a fixed regularization parameter, C=1.
- No hyperparameter optimization or nested cross-validation was performed.
- No voxel feature selection was conducted.
- The permutation test depends on an assumed within-run exchangeability scheme.
- The temporal-position analysis was exploratory and was not independently subjected to a significance test.
- The current permutation analysis does not establish that all potential temporal confounds have been eliminated.

## 6. Project Structure and Outputs

The project contains scripts, intermediate data, analysis results, visualizations, and reports.

Key analysis outputs include:

- Extracted VT ROI time series
- PSC exploratory signal matrices
- GLM design matrices and beta estimates
- Cross-run pattern correlation results
- SVM predictions and confusion matrices
- Experimental block sequence reconstruction
- Temporal-position classification results
- Permutation results and checkpoint files

The experimental-design analyses are organized under:

`analysis/experimental_design/`

The permutation test implementation and its outputs are organized under:

`analysis/experimental_design/permutation_parallel/`

The full research report is maintained separately under:

`reports/research_report.md`

## 7. Potential Next Steps

The initial decoding and permutation analyses are complete. Further work should prioritize methodological depth rather than simply adding more models.

Potential directions include:

1. **Assessing feature stability:** Examine whether voxel-weight patterns are consistent across training folds, while being careful not to interpret classifier weights directly as neural activation maps.
2. **Hyperparameter sensitivity:** Examine whether decoding performance is robust to different regularization strengths. If model selection is performed, use nested cross-validation.
3. **Closer comparison with the original Haxby analysis:** Explore cross-run pattern correlation analyses and the original paper's approach to distributed and overlapping representations.
4. **Cross-subject validation:** Extend the analysis to additional participants and examine whether the findings are consistent across individuals.
5. **Further investigation of temporal structure:** If the original experimental schedule or presentation logs become available, use them to define a more defensible permutation scheme.

These are possible extensions rather than completed results.

## 8. References

Haxby, J. V., et al. (2001). Distributed and overlapping representations of faces and objects in ventral temporal cortex. _Science, 293_(5539), 2425–2430.

Dataset and tools:

- [Haxby et al. (2001) — PubMed](https://pubmed.ncbi.nlm.nih.gov/11577229/)
- [Nilearn Documentation](https://nilearn.github.io/)
- [Scikit-learn Documentation](https://scikit-learn.org/)

---

_This document records the development of an exploratory analysis project. Results and interpretations may be revised as additional methodological checks are conducted._
