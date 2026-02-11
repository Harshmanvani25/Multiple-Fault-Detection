# -*- coding: utf-8 -*-
"""
Created on Thu Jan 29 11:16:17 2026

@author: Harsh
"""

import pandas as pd
import numpy as np
import os
import pywt

# =================================================
# BASIC DSP UTILITIES
# =================================================
def rms(x):
    return np.sqrt(np.mean(x**2))


def extract_wavelet_trend(signal, wavelet, level):
    coeffs = pywt.wavedec(signal, wavelet, level=level)
    A_L = coeffs[0]
    Ds = coeffs[1:]
    coeffs_trend = [A_L] + [np.zeros_like(d) for d in Ds]
    trend = pywt.waverec(coeffs_trend, wavelet)
    return trend[:len(signal)]


def compute_ader(signal, wavelet, level):
    """
    Approximation–Detail Energy Ratio (ADER)
    """
    coeffs = pywt.wavedec(signal, wavelet, level=level)
    A_L = coeffs[0]
    Ds = coeffs[1:]

    energy_A = np.sum(A_L ** 2)
    energy_D = np.sum([np.sum(d ** 2) for d in Ds])

    return energy_A / (energy_D + 1e-12)


# =================================================
# NEW: ZCR (RAW SIGNAL)
# =================================================
def zero_crossing_rate(x):
    return np.mean(np.diff(np.sign(x)) != 0)


# =================================================
# RMS FEATURE — EXACT COPY OF REFERENCE LOGIC
# =================================================
def compute_rms_ratio_feature_exact(file_path):
    """
    EXACT standalone RMS logic.
    DO NOT MODIFY.
    """
    df = pd.read_excel(file_path, sheet_name=SHEET_NAME)

    time_excel = df.iloc[:, 0].values
    signal_full = df.iloc[:, 1].values

    zero_index = np.argmin(np.abs(time_excel))

    end_index = min(zero_index + RMS_FEATURE_SAMPLES, len(signal_full))
    signal = signal_full[zero_index:end_index]

    trend = extract_wavelet_trend(signal, WAVELET, LEVEL)
    noise = signal - trend

    rms_feature_windows = []
    N = len(signal)

    for start in range(0, N - WINDOW_SIZE + 1, HOP_SIZE):
        sig_w = signal[start:start + WINDOW_SIZE]
        noise_w = noise[start:start + WINDOW_SIZE]

        rms_feat = rms(noise_w) / (rms(sig_w) + 1e-12)
        rms_feature_windows.append(rms_feat)

    return np.mean(rms_feature_windows)


# =================================================
# PATH SETTINGS
# =================================================
INPUT_FOLDER = r"D:\IPR SEM 8 Internship\Datasets\Halpha_shots_dataset_experimentation\All Faults\stack_at_zero"
OUTPUT_FOLDER = r"D:\IPR SEM 8 Internship\Datasets\Halpha_shots_dataset_experimentation"
MASTER_FILE = "validate_dataset1.xlsx"
SHEET_NAME = "HAlpha"

# =================================================
# LABEL CONFIGURATION
# =================================================
LABEL_VALUE = 4

# =================================================
# FEATURE SELECTION
# =================================================
FEATURES_TO_SAVE = [
    "mean_mean",
    "rms_ratio_mean",
    "ader",
    "zcr_raw"          # <-- NEW (OPTIONAL BUT RECOMMENDED)
]

# =================================================
# PARAMETERS (LOCKED)
# =================================================
START_TIME = 0.0
TOTAL_SAMPLES = 1500
WINDOW_SIZE = 100
HOP_SIZE = 80

RMS_FEATURE_SAMPLES = 700
WAVELET = "bior2.2"
LEVEL = 4

# =================================================
# SETUP
# =================================================
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
MASTER_PATH = os.path.join(OUTPUT_FOLDER, MASTER_FILE)


# =================================================
# MODULE 1: SAFE EXCEL READER
# =================================================
def read_shot_excel(file_path):
    try:
        return pd.read_excel(file_path, sheet_name=SHEET_NAME, header=None)
    except Exception:
        return None


# =================================================
# MODULE 2: PREPROCESS SHOT DATA
# =================================================
def preprocess_shot_dataframe(df):
    if isinstance(df.iloc[0, 0], str):
        df = df.iloc[1:].reset_index(drop=True)

    df.columns = ["Time_ms", "Signal"]
    df.sort_values("Time_ms", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# =================================================
# MODULE 3: FEATURE EXTRACTION
# =================================================
def extract_features_from_file(file_path, shot_name):
    df = read_shot_excel(file_path)
    if df is None:
        return zero_feature_dict(shot_name)

    df = preprocess_shot_dataframe(df)

    time_array = df["Time_ms"].values
    start_idx = np.argmin(np.abs(time_array - START_TIME))

    if start_idx + TOTAL_SAMPLES > len(df):
        return zero_feature_dict(shot_name)

    signal = df.iloc[
        start_idx:start_idx + TOTAL_SAMPLES, 1
    ].values

    # -----------------------------
    # EXISTING FEATURES
    # -----------------------------
    ader = compute_ader(signal, WAVELET, LEVEL)

    window_means = []
    window_vars = []

    for start in range(0, TOTAL_SAMPLES - WINDOW_SIZE + 1, HOP_SIZE):
        sig_w = signal[start:start + WINDOW_SIZE]
        window_means.append(np.mean(sig_w))
        window_vars.append(np.var(sig_w))

    rms_ratio_mean = compute_rms_ratio_feature_exact(file_path)

    # -----------------------------
    # NEW FEATURE: ZCR (RAW SIGNAL)
    # -----------------------------
    zcr_raw = zero_crossing_rate(signal)

    return {
        "Shot": shot_name,
        "mean_mean": np.mean(window_means),
        "var_mean":  np.var(window_means),
        "mean_var":  np.mean(window_vars),
        "var_var":   np.var(window_vars),
        "rms_ratio_mean": rms_ratio_mean,
        "ader": ader,
        "zcr_raw": zcr_raw
    }


# =================================================
# MODULE 4: ZERO FEATURE FALLBACK
# =================================================
def zero_feature_dict(shot_name):
    return {
        "Shot": shot_name,
        "mean_mean": 0.0,
        "var_mean":  0.0,
        "mean_var":  0.0,
        "var_var":   0.0,
        "rms_ratio_mean": 0.0,
        "ader": 0.0,
        "zcr_raw": 0.0
    }


# =================================================
# MODULE 5: PROCESS ALL SHOTS
# =================================================
def process_folder(input_folder):
    results = []

    for file in sorted(os.listdir(input_folder)):
        if not file.lower().endswith(".xlsx"):
            continue

        shot_name = os.path.splitext(file)[0]
        file_path = os.path.join(input_folder, file)

        features = extract_features_from_file(file_path, shot_name)
        features["Label"] = LABEL_VALUE

        filtered_features = {
            "Shot": features["Shot"],
            **{k: features[k] for k in FEATURES_TO_SAVE},
            "Label": features["Label"]
        }

        results.append(filtered_features)
        print(f"Processed shot: {shot_name}")

    return pd.DataFrame(results)


# =================================================
# MODULE 6: SAVE / APPEND MASTER FILE
# =================================================
def save_to_master(df_new):
    if os.path.exists(MASTER_PATH):
        df_existing = pd.read_excel(MASTER_PATH)
        df_final = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df_final = df_new

    df_final.to_excel(MASTER_PATH, index=False)
    print("\nAll features saved/appended to:")
    print(MASTER_PATH)


# =================================================
# MAIN EXECUTION
# =================================================
if __name__ == "__main__":
    df_results = process_folder(INPUT_FOLDER)
    save_to_master(df_results)
