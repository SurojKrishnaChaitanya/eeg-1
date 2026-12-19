# EEG Motor Imagery Classification (PhysioNet EEGBCI)

End-to-end, leak-free Brain–Computer Interface (BCI) pipeline classifying **imagined left-hand (`T1 -> 0`) vs. right-hand (`T2 -> 1`)** movement from scalp EEG, built following **Lotte et al. (2018)**.

## Dataset & Design
- **Source:** PhysioNet Motor Movement/Imagery (`mne.datasets.eegbci`), runs `[4, 8, 12]`
- **Cohort:** Subjects `S01–S20` (160 Hz, 64 channels, 45 trials/subject, **900 trials total**)
- **Window:** `0.0–4.0s` post-cue (`641` samples per trial)
- **Leakage control:** Fixed zero-phase FIR bandpass filters; CSP, scaling, and classifiers fit strictly inside Scikit-Learn `Pipeline` folds using `LeaveOneGroupOut` (by run for within-subject, by subject for cross-subject).

## Key Results (`S01–S20`, 900 Trials)

### Within-Subject (`LeaveOneGroupOut` by Run, ~30 Train Trials/Fold)
| Model | Mean Acc | Median Acc | Std Acc | Mean-Fold AUC | Gap (Tr–Val) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dummy (Chance) | 0.508 | 0.511 | 0.023 | 0.500 | 0.009 |
| 64ch 8–30 Hz \| CSP(4) + LDA | 0.606 | 0.600 | 0.115 | 0.667 | 0.316 |
| 21ch 8–30 Hz \| CSP(4) + LDA | 0.619 | 0.600 | 0.141 | **0.670** | 0.269 |
| **21ch 8–30 Hz \| CSP(4) + SVM** | **0.636** | 0.589 | 0.131 | 0.667 | **0.266** |
| 21ch Mu+Beta \| FBCSP(8) + LDA | 0.610 | 0.567 | 0.162 | 0.668 | 0.360 |
| 21ch Mu+Beta \| FBCSP(8) + SVM | 0.614 | 0.589 | 0.167 | 0.665 | 0.366 |

### Cross-Subject (`LeaveOneGroupOut` by Subject, 855 Train Trials/Fold)
| Model | LOSO Acc | Acc Std | Mean-Subj AUC | Pooled AUC | Gap (Tr–Val) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dummy (Chance) | 0.506 | 0.018 | 0.500 | 0.500 | 0.000 |
| 64ch 8–30 Hz \| CSP(4) + LDA | 0.551 | 0.099 | 0.649 | 0.574 | 0.074 |
| 21ch 8–30 Hz \| CSP(4) + LDA | 0.571 | 0.124 | 0.647 | 0.589 | 0.040 |
| 21ch 8–30 Hz \| CSP(4) + SVM | 0.576 | 0.125 | 0.645 | 0.587 | 0.035 |
| 21ch Mu+Beta \| FBCSP(8) + LDA | 0.598 | 0.135 | 0.660 | 0.621 | 0.044 |
| **21ch Mu+Beta \| FBCSP(8) + SVM** | **0.604** | 0.130 | **0.662** | **0.624** | **0.039** |

**Core insight:** A classic bias–variance flip—on tiny 30-trial per-subject folds, simpler `21ch 8–30 Hz CSP(4)` generalizes best, whereas with 855 cross-subject trials, dual-band `21ch Mu+Beta FBCSP(8) + Linear SVM` dominates every metric with almost no overfitting (`0.039` gap).

## Packaged Artifact
`python package_model.py` exports a self-contained pipeline (`MotorChannelSelector -> BandpassFilterBank -> FilterBankCSP -> StandardScaler -> SVC`) refit on all 900 trials from `S01–S20`:
- `artifacts/eeg_mi_cross_subject_v1.joblib` (accepts raw `(n_trials, 64, 641)` windows in Volts)
- `artifacts/metadata.json` (channel order, sampling rate, bands, label map, metrics, versions)
- `eeg_transformers.py` (importable custom Scikit-Learn transformers required when unpickling)

### Verification Highlights
- Intermediate shapes: `(5, 64, 641) -> (5, 21, 641) -> (5, 2, 21, 641) -> (5, 8) -> (5,)`
- Single-window vs. batch invariance: passed
- Bad-shape guardrail (`(1, 641, 64)` rejected with `ValueError`): passed
- Epoch vs. continuous FIR filter parity: `97.00%` agreement (`r = 0.9880`)

## Future Work
- Wrap `artifacts/eeg_mi_cross_subject_v1.joblib` in a FastAPI + Pydantic service (`/health`, `/predict`).
- Explore Riemannian geometry / Tangent Space classification (Lotte et al., 2018) and subject alignment across all 109 PhysioNet subjects.

## Reference
Lotte, F., et al. (2018). *A review of classification algorithms for EEG-based brain–computer interfaces: a 10 year update.* Journal of Neural Engineering, 15(3), 031005.
