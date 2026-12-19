"""Builds, verifies, and exports the Phase 8 end-to-end EEG Motor Imagery Pipeline."""

import json
import platform
import time
from pathlib import Path

import joblib
import mne
import numpy as np
import sklearn
from mne.datasets import eegbci
from mne.io import concatenate_raws, read_raw_edf
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from eeg_transformers import BandpassFilterBank, FilterBankCSP, MotorChannelSelector

mne.set_log_level("WARNING")

SUBJECTS = list(range(1, 21))
RUNS = [4, 8, 12]
EVENT_MAP = {"T0": 1, "T1": 2, "T2": 3}
MI_EVENT_ID = {"left_hand": 2, "right_hand": 3}
SFREQ = 160.0
BANDS = ((8.0, 12.0), (13.0, 30.0))

ARTIFACT_DIR = Path("artifacts")
MODEL_PATH = ARTIFACT_DIR / "eeg_mi_cross_subject_v1.joblib"
METADATA_PATH = ARTIFACT_DIR / "metadata.json"


def load_raw_and_continuous_filtered_epochs(subj):
    raw_files = eegbci.load_data(subjects=subj, runs=RUNS)
    raw_list = [read_raw_edf(f, preload=True, verbose=False) for f in raw_files]

    if {r.info["sfreq"] for r in raw_list} != {SFREQ}:
        print(f"Skipping S{subj:02d}: unexpected sfreq")
        return None

    raw = concatenate_raws(raw_list)
    eegbci.standardize(raw)
    events, _ = mne.events_from_annotations(raw, event_id=EVENT_MAP, verbose=False)

    # 1. Unfiltered raw epoch windows (exact inference-time format)
    ep_raw = mne.Epochs(
        raw,
        events=events,
        event_id=MI_EVENT_ID,
        tmin=0.0,
        tmax=4.0,
        picks="eeg",
        baseline=None,
        preload=True,
        verbose=False,
    )

    # 2. Continuous-filtered epochs strictly for checking train/serve filter parity
    ep_cont_bands = []
    for l_freq, h_freq in BANDS:
        raw_f = raw.copy().filter(
            l_freq=l_freq,
            h_freq=h_freq,
            method="fir",
            phase="zero",
            fir_window="hamming",
            verbose=False,
        )
        ep_f = mne.Epochs(
            raw_f,
            events=events,
            event_id=MI_EVENT_ID,
            tmin=0.0,
            tmax=4.0,
            picks="eeg",
            baseline=None,
            preload=True,
            verbose=False,
        )
        assert np.array_equal(ep_raw.selection, ep_f.selection)
        ep_cont_bands.append(ep_f.get_data(copy=True))

    ch_names = list(ep_raw.ch_names)
    motor_chs = [ch for ch in ch_names if ch.startswith(("FC", "C", "CP"))]
    motor_idx = [ch_names.index(ch) for ch in motor_chs]

    X_raw = ep_raw.get_data(copy=True)
    X_cont_fb = np.stack([b[:, motor_idx, :] for b in ep_cont_bands], axis=1)
    y = (ep_raw.events[:, 2] == 3).astype(int)  # 0=left_hand, 1=right_hand
    return ch_names, motor_chs, motor_idx, X_raw, X_cont_fb, y


def main():
    t0 = time.time()
    ARTIFACT_DIR.mkdir(exist_ok=True)

    X_raw_list, X_cont_list, y_list = [], [], []
    ref_ch_names, ref_motor_chs, ref_motor_idx = None, None, None

    print("=== LOADING CACHED SUBJECTS 1-20 FOR FINAL REFIT ===")
    for subj in SUBJECTS:
        out = load_raw_and_continuous_filtered_epochs(subj)
        if out is None:
            continue
        ch_names, motor_chs, motor_idx, X_raw, X_cont_fb, y = out
        if ref_ch_names is None:
            ref_ch_names, ref_motor_chs, ref_motor_idx = ch_names, motor_chs, motor_idx
        else:
            assert ch_names == ref_ch_names, f"Channel mismatch on S{subj:02d}"
            assert X_raw.shape[2] == X_raw_list[0].shape[2], f"Time mismatch on S{subj:02d}"
        X_raw_list.append(X_raw)
        X_cont_list.append(X_cont_fb)
        y_list.append(y)

    X_all_raw = np.concatenate(X_raw_list, axis=0)
    X_all_cont_fb = np.concatenate(X_cont_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)
    print(f"Pooled X_all_raw: {X_all_raw.shape} | y_all: {y_all.shape} | loaded in {time.time() - t0:.1f}s")

    # Build complete self-contained Pipeline (raw 64ch window -> prediction)
    full_pipeline = Pipeline([
        (
            "select_motor",
            MotorChannelSelector(
                channel_indices=ref_motor_idx,
                n_input_channels=len(ref_ch_names),
                expected_n_times=int(X_all_raw.shape[2]),
            ),
        ),
        ("filter_bank", BandpassFilterBank(sfreq=SFREQ, bands=BANDS, pad="reflect_limited")),
        ("fbcsp", FilterBankCSP(n_components=4, reg="ledoit_wolf", log=True)),
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="linear", C=1.0)),
    ])

    print("Fitting end-to-end Pipeline on all 900 raw windows...")
    full_pipeline.fit(X_all_raw, y_all)

    # Save serialized Pipeline + standalone metadata.json
    joblib.dump(full_pipeline, MODEL_PATH)

    metadata = {
        "model_name": "21ch Mu+Beta | FBCSP(8) + Linear SVM",
        "model_version": "1.0.0",
        "pipeline_file": MODEL_PATH.name,
        "module_dependency": "eeg_transformers.py",
        "task": "binary_eeg_motor_imagery_cross_subject",
        "dataset": "PhysioNet EEGBCI (mne.datasets.eegbci)",
        "runs_used": RUNS,
        "n_subjects_trained": len(X_raw_list),
        "n_trials_trained": int(len(y_all)),
        "sampling_rate_hz": SFREQ,
        "epoch_window_sec": [0.0, 4.0],
        "expected_input_shape": ["n_trials", len(ref_ch_names), int(X_all_raw.shape[2])],
        "expected_input_units": "Volts (V)",
        "channel_order_64": ref_ch_names,
        "selected_motor_channels_21": ref_motor_chs,
        "motor_channel_indices": ref_motor_idx,
        "filter_bands_hz": [list(b) for b in BANDS],
        "filter_method": "FIR zero-phase Hamming (pad='reflect_limited')",
        "use_car": False,
        "car_note": "Ablated on S01; excluded because it did not improve 21ch AUC.",
        "fbcsp_n_components_per_band": 4,
        "fbcsp_reg": "ledoit_wolf",
        "total_features": 8,
        "classifier": "SVC(kernel='linear', C=1.0)",
        "decision_output": "decision_function (signed margin; >= 0.0 -> right_hand)",
        "label_map": {"0": "left_hand", "1": "right_hand"},
        "cross_subject_loso_metrics_s01_s20": {
            "accuracy": 0.604,
            "accuracy_std": 0.130,
            "mean_subject_roc_auc": 0.662,
            "pooled_roc_auc": 0.624,
            "train_val_gap": 0.039,
            "chance_baseline_accuracy": 0.506,
        },
        "within_subject_reference_s01_s20": {
            "best_personalized_model": "21ch 8-30Hz | CSP(4) + Linear SVM",
            "mean_accuracy": 0.636,
            "mean_fold_roc_auc": 0.667,
            "train_val_gap": 0.266,
            "note": "Simpler 4-feature model generalizes slightly better on tiny 30-trial per-subject folds.",
        },
        "library_versions": {
            "python": platform.python_version(),
            "mne": mne.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # --- VERIFICATION SMOKE TESTS ---
    print("\n=== PHASE 8 RELOAD & SHAPE VERIFICATION ===")
    loaded_pipe = joblib.load(MODEL_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        loaded_meta = json.load(f)

    # 1. Step-by-step intermediate shape check on a 5-trial batch
    X_batch = X_all_raw[:5]
    s1 = loaded_pipe.named_steps["select_motor"].transform(X_batch)
    s2 = loaded_pipe.named_steps["filter_bank"].transform(s1)
    s3 = loaded_pipe.named_steps["fbcsp"].transform(s2)
    s4 = loaded_pipe.named_steps["scaler"].transform(s3)
    preds_batch = loaded_pipe.predict(X_batch)
    scores_batch = loaded_pipe.decision_function(X_batch)

    print(f"Input batch:       {X_batch.shape}")
    print(f"After MotorSelect: {s1.shape}  (expected: (5, 21, 641))")
    print(f"After FilterBank:  {s2.shape}  (expected: (5, 2, 21, 641))")
    print(f"After FBCSP:       {s3.shape}  (expected: (5, 8))")
    print(f"After Scaler:      {s4.shape}  (expected: (5, 8))")
    print(f"Predictions:       {preds_batch.tolist()} (shape {preds_batch.shape})")
    print(f"Decision scores:   {np.round(scores_batch, 4).tolist()}")

    # 2. Single-window vs. batch invariance check (crucial for future API serving)
    X_single = X_all_raw[0:1]
    pred_single = loaded_pipe.predict(X_single)[0]
    score_single = loaded_pipe.decision_function(X_single)[0]
    assert pred_single == preds_batch[0]
    assert np.isclose(score_single, scores_batch[0], atol=1e-9)
    print(f"Single-window invariance PASS: shape {X_single.shape} -> pred={pred_single}, score={score_single:.4f}")

    # 3. Invalid-input guardrail check (should raise ValueError on transposed tensor)
    try:
        loaded_pipe.predict(np.transpose(X_single, (0, 2, 1)))
        raise RuntimeError("Guardrail failed: transposed shape was accepted!")
    except ValueError as err:
        print(f"Bad-shape guardrail PASS: caught ValueError -> {err}")

    # 4. Epoch-filtered vs. continuous-filtered parity check across all 900 trials
    # (Strictly checks filter-mode alignment; unbiased scores are in Phase 7B.)
    preds_ep = loaded_pipe.predict(X_all_raw)
    scores_ep = loaded_pipe.decision_function(X_all_raw)
    tail_pipe = Pipeline(loaded_pipe.steps[2:])  # fbcsp -> scaler -> svm
    preds_cont = tail_pipe.predict(X_all_cont_fb)
    scores_cont = tail_pipe.decision_function(X_all_cont_fb)

    agreement = float(np.mean(preds_ep == preds_cont)) * 100.0
    corr = float(np.corrcoef(scores_ep, scores_cont)[0, 1])
    print(f"Filter-mode parity (epoch vs. continuous FIR): {agreement:.2f}% agreement | score r = {corr:.4f}")

    # 5. File sizes on disk
    print(
        f"\nSaved {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1024:.1f} KB) and "
        f"{METADATA_PATH} ({METADATA_PATH.stat().st_size / 1024:.1f} KB)"
    )
    print(f"Metadata verified -> model: {loaded_meta['model_name']} | classes: {loaded_meta['label_map']}")


if __name__ == "__main__":
    main()