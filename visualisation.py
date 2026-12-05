# visualisation.py

import os
import sys
import glob
import ast
import argparse
import logging

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Globals
GLOBAL_RPPG_VMIN    = -0.5
GLOBAL_RPPG_VMAX    =  0.5
GLOBAL_WAVELET_VMIN =  0.0
GLOBAL_WAVELET_VMAX =  0.5
CWTSCALES           = np.arange(8, 32)

def visualize_chunk(csv_file, out_dir, fps):
    """
    Given one chunk CSV, load its rPPG heatmap .npy to infer length,
    then plot and save *only* the rPPG heatmap and the CWT-feature heatmap.
    """
    os.makedirs(out_dir, exist_ok=True)
    sample = os.path.splitext(os.path.basename(csv_file))[0]

    # 1) Determine rPPG .npy path and guard against missing file
    data_root   = os.path.dirname(os.path.dirname(csv_file))
    rppg_dir    = os.path.join(data_root, "rppg_heatmaps")
    rppg_path   = os.path.join(rppg_dir, f"{sample}_rppg_heatmap.npy")

    if not os.path.exists(rppg_path):
        logging.warning(f"Skipping visualization for {sample}: missing rPPG heatmap at {rppg_path}")
        return

    try:
        H = np.load(rppg_path)  # shape (regions, frames)
    except Exception as e:
        logging.warning(f"Skipping visualization for {sample}: failed to load {rppg_path}: {e}")
        return

    # 2) Load wavelet-feature vectors from CSV and stack into M
    df = pd.read_csv(csv_file)
    M_list = []
    for val in df["Wavelet_Feature"]:
        try:
            arr = np.array(ast.literal_eval(val))
            M_list.append(arr)
        except Exception as e:
            logging.warning(f"Skipping visualization for {sample}: bad Wavelet_Feature entry: {e}")
            return
    M = np.vstack(M_list)  # shape (regions, scales)

    # ——— Plot rPPG heatmap ———
    fig, ax = plt.subplots(figsize=(10,6))
    pcm = ax.imshow(H, aspect='auto', vmin=GLOBAL_RPPG_VMIN, vmax=GLOBAL_RPPG_VMAX)
    ax.set_xlabel("Frame Index")
    ax.set_ylabel("Region Index")
    ax.set_title(f"rPPG Heatmap – {sample}")
    fig.colorbar(pcm, ax=ax, label="Amplitude")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{sample}_rppg_heatmap.png"), dpi=300)
    plt.close(fig)

    # ——— Plot CWT-feature heatmap ———
    fig, ax = plt.subplots(figsize=(10,6))
    pcm = ax.imshow(M, aspect='auto', vmin=GLOBAL_WAVELET_VMIN, vmax=GLOBAL_WAVELET_VMAX)
    ax.set_xticks(np.arange(len(CWTSCALES)))
    ax.set_xticklabels(CWTSCALES)
    ax.set_xlabel("Scale")
    ax.set_ylabel("Region Index")
    ax.set_title(f"CWT-Feature Heatmap – {sample}")
    fig.colorbar(pcm, ax=ax, label="Mean |coeff|")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{sample}_cwt_heatmap.png"), dpi=300)
    plt.close(fig)


def batch_visualize(signals_dir, figures_base, fps=30):
    """
    For each chunk CSV in signals_dir:
      • Create <figures_base>/<sample>/
      • Call visualize_chunk() to emit *only* the two heatmap PNGs.
    """
    csvs = sorted(glob.glob(os.path.join(signals_dir, "*.csv")))
    if not csvs:
        print(f"[!] No CSVs found in {signals_dir}", file=sys.stderr)
        return

    for csv_file in csvs:
        sample = os.path.splitext(os.path.basename(csv_file))[0]
        out_dir = os.path.join(figures_base, sample)
        print(f"Visualising heatmaps for {sample} → {out_dir}")
        visualize_chunk(csv_file, out_dir, fps)


def parse_args():
    p = argparse.ArgumentParser(description="Visualise only rPPG & CWT heatmaps")
    p.add_argument("--data-dir", type=str, required=True,
                   help="Path to data/rppg_signals folder")
    p.add_argument("--out-dir",  type=str, required=True,
                   help="Where to put output_images")
    p.add_argument("--fps",      type=float, default=30,
                   help="Frame rate used (for time axis, if needed)")
    return p.parse_args()

def main():
    args = parse_args()
    batch_visualize(args.data_dir, args.out_dir, fps=args.fps)

if __name__ == "__main__":
    main()
