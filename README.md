# Haxby fMRI: Multivariate Pattern Analysis

## Research Question

Can visual stimulus categories be decoded from
multivoxel activity patterns in the ventral temporal cortex?

## Dataset

Haxby et al. (2001), Subject 2.

## Methods

- fMRI preprocessing and ROI extraction
- GLM and Beta estimation
- Linear SVM classification
- Leave-One-Run-Out cross-validation
- Within-Run label permutation test (10,000 permutations)

## Main Results

| Metric                      | Result |
| --------------------------- | -----: |
| Cross-Run Accuracy          | 76.04% |
| Permutation Mean            | 12.50% |
| Permutation 99th Percentile | 21.88% |
| Permutation Maximum         | 31.25% |
| Empirical p-value           | 0.0001 |

## Research Report

See [Full Research Report](reports/research_report.md).

## Limitations

- Single-subject analysis (Subject 2)
- Original stimulus randomization mechanism not confirmed
- Potential temporal-position effects require further investigation

## Reference

Haxby et al. (2001), Science.
