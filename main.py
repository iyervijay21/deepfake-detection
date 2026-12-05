# main.py
import sys
import argparse
import logging
import glob
import os
from tqdm import tqdm

from config import Config
from pipeline_controller import RppgPipeline
from visualisation import batch_visualize

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)]
    )

def parse_arguments():
    p = argparse.ArgumentParser(description="Batch rPPG pipeline for .avi videos")
    p.add_argument(
        "--config",      type=str,
        help="Path to JSON config file", default=None
    )
    p.add_argument(
        "--input-dir",   type=str,
        help="Directory containing .avi videos (overrides config)",
        default=None
    )
    p.add_argument(
        "--output-base", type=str,
        help="Base directory for per‑video outputs (overrides config)",
        default=None
    )
    return p.parse_args()

def main():
    setup_logging()
    args   = parse_arguments()
    config = Config(args.config)

    # override from CLI
    if args.input_dir:
        config.VIDEO_DIR       = args.input_dir
    if args.output_base:
        config.OUTPUT_BASE_DIR = args.output_base

    # ensure required
    if not config.VIDEO_DIR or not config.OUTPUT_BASE_DIR:
        logging.error(
            "Both VIDEO_DIR and OUTPUT_BASE_DIR must be set, "
            "either in the JSON config or via --input-dir/--output-base."
        )
        sys.exit(1)

    # find all .avi in the folder
    videos = sorted(glob.glob(os.path.join(config.VIDEO_DIR, "*.avi")))
    if not videos:
        logging.error(f"No .avi files found in {config.VIDEO_DIR}")
        sys.exit(1)

    # Batch‐level progress bar over all videos
    for vid_path in tqdm(videos, desc="Processing videos", unit="video"):
        name = os.path.basename(vid_path)
        logging.info(f"=== Processing {name} ===")

        # run the chunked pipeline (writes CSVs + .npy data)
        pipeline = RppgPipeline(vid_path, config)
        pipeline.process_video()

        # optionally visualise *only* the two heatmaps
        if config.VISUALISE:
            signals_dir = pipeline.signals_dir
            video_root  = os.path.dirname(signals_dir)
            figs_base   = os.path.join(video_root, config.VISUAL_DIR_NAME)
            logging.info(f"Visualising heatmaps in {signals_dir} → {figs_base}")
            batch_visualize(signals_dir, figs_base, fps=config.FPS)

if __name__ == "__main__":
    main()
