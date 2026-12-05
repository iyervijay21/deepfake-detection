# pipeline_controller.py

import os
import re
import glob
import logging
import cv2
import numpy as np
import dlib
from collections import deque
from tqdm import tqdm

from face_processor import FaceProcessor
from signal_processor import SignalProcessor

# ─── Config ───
DETECT_EVERY_N_FRAMES = 6    # run full face detection every N frames

class RppgPipeline:
    """Batch pipeline using frame-skip logic + dlib.correlation_tracker."""
    def __init__(self, video_path, config):
        self.video_path = video_path
        self.config     = config

        base     = config.OUTPUT_BASE_DIR
        vid_name = os.path.splitext(os.path.basename(video_path))[0]
        self.data = os.path.join(base, vid_name, "data")
        os.makedirs(self.data, exist_ok=True)

        # output dirs
        self.signals_dir       = os.path.join(self.data, "rppg_signals")
        self.scaleograms_dir   = os.path.join(self.data, "scaleograms")
        self.rppg_heatmaps_dir = os.path.join(self.data, "rppg_heatmaps")
        self.cwt_heatmaps_dir  = os.path.join(self.data, "cwt_heatmaps")
        for d in (self.signals_dir, self.scaleograms_dir,
                  self.rppg_heatmaps_dir, self.cwt_heatmaps_dir):
            os.makedirs(d, exist_ok=True)

        # video
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open {video_path}")
        self.fps         = config.FPS
        self.window_size = int(config.WINDOW_DURATION * self.fps)

        # face + landmark
        self.face_processor = FaceProcessor(config.PREDICTOR_PATH)

        # ID tracking
        self.trackers       = {}   # fid -> dlib.rectangle
        self.corr_trackers  = {}   # fid -> dlib.correlation_tracker
        self.next_face_id   = 0
        self.missing_counts = {}
        self.max_missing    = 30

        # buffers + skip flags
        self.buffers     = {}
        self.skip_window = {}  # fid -> bool

        self.subregions = [
            "forehead_sub1","forehead_sub2","forehead_sub3",
            "forehead_sub4","forehead_sub5","forehead_sub6",
            "left_cheek_sub1","left_cheek_sub2","left_cheek_sub3","left_cheek_sub4",
            "right_cheek_sub1","right_cheek_sub2","right_cheek_sub3","right_cheek_sub4"
        ]

    def assign_face_ids(self, dets):
        matches, used, ious = {}, set(), []
        # compute IoU between new dets and old trackers
        for di, det in enumerate(dets):
            db = (det.left(), det.top(), det.right(), det.bottom())
            for fid, prev in self.trackers.items():
                pb = (prev.left(), prev.top(), prev.right(), prev.bottom())
                xA = max(db[0], pb[0]); yA = max(db[1], pb[1])
                xB = min(db[2], pb[2]); yB = min(db[3], pb[3])
                interA = max(0, xB-xA) * max(0, yB-yA)
                areaA = (db[2]-db[0])*(db[3]-db[1])
                areaB = (pb[2]-pb[0])*(pb[3]-pb[1])
                iou = interA / (areaA+areaB-interA) if (areaA+areaB-interA)>0 else 0
                if iou > 0.3:
                    ious.append((iou, di, fid))
        # greedy match by IoU
        for score, di, fid in sorted(ious, reverse=True):
            if di not in matches and fid not in used:
                matches[di] = fid
                used.add(fid)
        # new detections get new IDs
        for di in range(len(dets)):
            if di not in matches:
                matches[di] = self.next_face_id
                self.next_face_id += 1
        # update trackers + missing count
        new_trackers, new_missing = {}, {}
        for di, fid in matches.items():
            new_trackers[fid] = dets[di]
            new_missing[fid]  = 0
        for fid in self.trackers:
            if fid not in new_trackers:
                cnt = self.missing_counts.get(fid, 0) + 1
                if cnt < self.max_missing:
                    new_trackers[fid] = self.trackers[fid]
                    new_missing[fid]  = cnt
        self.trackers, self.missing_counts = new_trackers, new_missing
        return matches

    def process_video(self):
        # ── Resume logic: find highest existing window index ──
        pattern = os.path.splitext(os.path.basename(self.video_path))[0] + "_win*_face*.csv"
        existing = glob.glob(os.path.join(self.signals_dir, pattern))
        idxs = []
        for p in existing:
            m = re.search(r"_win(\d{3})_", os.path.basename(p))
            if m:
                idxs.append(int(m.group(1)))
        start_win = max(idxs) + 1 if idxs else 0
        start_frame = start_win * self.window_size

        if start_frame > 0:
            logging.info(f"Resuming {self.video_path} at window {start_win} (frame {start_frame})")
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            frame_idx = start_frame
        else:
            frame_idx = 0

        total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        logging.info(f"Processing {self.video_path}: {total} frames @ {self.fps} FPS (starting at {frame_idx})")
        pbar = tqdm(total=total, desc=os.path.basename(self.video_path), unit="frame")
        if frame_idx:
            pbar.update(frame_idx)

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            pbar.update(1)
            frame_idx += 1

            gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # ─── Detection or Tracking ───
            if frame_idx % DETECT_EVERY_N_FRAMES == 1:
                dets = self.face_processor.face_detector(gray_full, 1)
                dets = sorted(dets, key=lambda r: r.left())
                det2id = self.assign_face_ids(dets)

                self.corr_trackers.clear()
                for di, det in enumerate(dets):
                    fid = det2id[di]
                    ct = dlib.correlation_tracker()
                    ct.start_track(frame, det)
                    self.corr_trackers[fid] = ct

                landmarks = {}
                for di, det in enumerate(dets):
                    fid = det2id[di]
                    shape = self.face_processor.landmark_predictor(gray_full, det)
                    pts = np.array([[p.x, p.y] for p in shape.parts()])
                    landmarks[fid] = pts
            else:
                landmarks = {}
                for fid, ct in self.corr_trackers.items():
                    ct.update(frame)
                    pos = ct.get_position()
                    rect = dlib.rectangle(
                        int(pos.left()), int(pos.top()),
                        int(pos.right()), int(pos.bottom())
                    )
                    self.trackers[fid] = rect
                    shape = self.face_processor.landmark_predictor(gray_full, rect)
                    pts = np.array([[p.x, p.y] for p in shape.parts()])
                    landmarks[fid] = pts

            # ─── Init buffers + skip flags for new faces ───
            for fid in landmarks:
                if fid not in self.buffers:
                    self.buffers[fid]     = {r: deque(maxlen=self.window_size) for r in self.subregions}
                    self.skip_window[fid] = False

            # ─── Extract & accumulate ROI means ───
            for fid, pts in landmarks.items():
                f_rois = self.face_processor.split_forehead_into_small_rois_from_landmarks(frame, pts) or []
                l_rois = self.face_processor.split_left_cheek_into_small_rois_from_landmarks(frame, pts) or []
                r_rois = self.face_processor.split_right_cheek_into_small_rois_from_landmarks(frame, pts) or []

                def process_rois(rois, prefix, count):
                    for j in range(count):
                        roi = rois[j] if j < len(rois) else None
                        if roi is None or roi.size == 0:
                            self.skip_window[fid] = True
                            avg = np.zeros((1,3), dtype=np.float32)
                        else:
                            avg = np.mean(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB),
                                          axis=(0,1), keepdims=True)
                        self.buffers[fid][f"{prefix}{j+1}"].append(avg)

                process_rois(f_rois, "forehead_sub", 6)
                process_rois(l_rois, "left_cheek_sub", 4)
                process_rois(r_rois, "right_cheek_sub", 4)

            # ─── Flush full window if ready ───
            for fid, deqs in list(self.buffers.items()):
                if all(len(deqs[r]) == self.window_size for r in self.subregions):
                    idx    = frame_idx // self.window_size
                    sample = f"{os.path.basename(self.video_path)}_win{idx:03d}_face{fid}"
                    logging.info(f"Writing chunk: {sample}")

                    # skip if flagged or already exists
                    csv_path = os.path.join(self.signals_dir, f"{sample}.csv")
                    if self.skip_window.get(fid, False):
                        logging.warning(f"Skipping {sample}: missing ROI in window")
                    elif os.path.exists(csv_path):
                        logging.info(f"Skipping {sample}: already exists")
                    else:
                        sp = SignalProcessor(csv_file=csv_path)
                        try:
                            H, M, cwt_dict = sp.process_all_sub_regions(
                                sample, deqs, self.fps, self.config.WINDOW_DURATION
                            )
                            if np.isnan(H).any() or np.isnan(M).any():
                                raise ValueError("NaN in heatmap output")
                            # save outputs
                            for region, mat in cwt_dict.items():
                                np.save(
                                    os.path.join(self.scaleograms_dir,
                                                 f"{sample}_{region}_scaleogram.npy"),
                                    mat
                                )
                            np.save(
                                os.path.join(self.rppg_heatmaps_dir,
                                             f"{sample}_rppg_heatmap.npy"), H
                            )
                            np.save(
                                os.path.join(self.cwt_heatmaps_dir,
                                             f"{sample}_cwt_heatmap.npy"), M
                            )
                        except Exception as e:
                            logging.warning(f"Skipping {sample} due to error: {e}")

                    # clear buffers and reset skip flag
                    for buf in deqs.values():
                        buf.clear()
                    self.skip_window[fid] = False

        pbar.close()
        self.cap.release()
        logging.info("Finished processing.")
