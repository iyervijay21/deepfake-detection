# infer.py

import os
import glob
import argparse
from collections import deque

import cv2
import dlib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    roc_auc_score, accuracy_score,
    confusion_matrix, roc_curve
)
import matplotlib.pyplot as plt
from tqdm import tqdm

from signal_processor import SignalProcessor
from face_processor import FaceProcessor
from train_heatmap_classifier import HybridHeatmapViT

DETECT_EVERY_N_FRAMES = 6
SUBREGIONS = [
    "forehead_sub1","forehead_sub2","forehead_sub3",
    "forehead_sub4","forehead_sub5","forehead_sub6",
    "left_cheek_sub1","left_cheek_sub2","left_cheek_sub3","left_cheek_sub4",
    "right_cheek_sub1","right_cheek_sub2","right_cheek_sub3","right_cheek_sub4"
]

# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------
def rect_to_bbox(rect):
    return rect.left(), rect.top(), rect.right(), rect.bottom()

def iou(boxA, boxB):
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    interW, interH = max(0, xB-xA), max(0, yB-yA)
    interA = interW * interH
    areaA = (boxA[2]-boxA[0])*(boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0])*(boxB[3]-boxB[1])
    union = areaA + areaB - interA
    return interA/union if union>0 else 0

def assign_face_ids(dets, trackers, missing, next_id, max_miss=30):
    matches, used, ious = {}, set(), []
    for di, det in enumerate(dets):
        db = rect_to_bbox(det)
        for fid, prev in trackers.items():
            pb = rect_to_bbox(prev)
            score = iou(db, pb)
            if score>0.3:
                ious.append((score, di, fid))
    for score, di, fid in sorted(ious, reverse=True):
        if di not in matches and fid not in used:
            matches[di]=fid; used.add(fid)
    for di in range(len(dets)):
        if di not in matches:
            matches[di]=next_id; next_id+=1
    new_track,new_miss={},{}
    for di,fid in matches.items():
        new_track[fid]=dets[di]; new_miss[fid]=0
    for fid in trackers:
        if fid not in new_track:
            cnt = missing.get(fid,0)+1
            if cnt<max_miss:
                new_track[fid]=trackers[fid]; new_miss[fid]=cnt
    return matches,new_track,new_miss,next_id

def plot_metrics(scores, labels, threshold, show_plots, prefix):
    preds = [1 if s>=threshold else 0 for s in scores]
    auc   = roc_auc_score(labels, scores)
    acc   = accuracy_score(labels, preds)
    cm    = confusion_matrix(labels, preds)
    print(f"\n[{prefix}] ROC-AUC: {auc:.4f}, Accuracy: {acc:.4f}")
    print(f"[{prefix}] Confusion Matrix:\n{cm}")

    # ROC curve
    fpr, tpr, _ = roc_curve(labels, scores)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC={auc:.4f}")
    plt.plot([0,1],[0,1],'k--')
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(f"{prefix} ROC Curve"); plt.legend(); plt.grid(True)
    plt.savefig(f"{prefix}_roc_curve.png")
    if show_plots: plt.show()
    plt.close()

    # Accuracy vs Threshold
    thresholds = np.linspace(0,1,100)
    accs = [accuracy_score(labels, [1 if s>=t else 0 for s in scores]) for t in thresholds]
    plt.figure()
    plt.plot(thresholds, accs)
    plt.axvline(threshold, color='r', linestyle='--', label=f"thr={threshold}")
    plt.xlabel("Threshold"); plt.ylabel("Accuracy")
    plt.title(f"{prefix} Accuracy vs Threshold"); plt.legend(); plt.grid(True)
    plt.savefig(f"{prefix}_threshold_validation.png")
    if show_plots: plt.show()
    plt.close()

def plot_confidence_scatter(sample_ids, scores, labels, threshold=0.5, figsize=(14,6), prefix="conf_scatter"):
    import matplotlib as mpl
    x = np.arange(len(scores))
    cmap = mpl.colors.ListedColormap(['red','gray'])
    norm = mpl.colors.BoundaryNorm([0,0.5,1], cmap.N)

    fig, ax = plt.subplots(figsize=figsize)
    sc = ax.scatter(x, scores, c=labels, cmap=cmap, norm=norm, s=80, edgecolors='black')
    ax.axhline(threshold, color='gray', linestyle='--', linewidth=1.5, label=f"Threshold = {threshold}")
    ax.set_xticks(x)
    ax.set_xticklabels(sample_ids, rotation=90, fontsize=8)
    ax.set_xlim(-0.5, len(scores)-0.5)
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Fake-confidence")
    ax.set_title(f"Inference ({prefix})")
    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ticks=[0.25,0.75], pad=0.02)
    cbar.ax.set_yticklabels(['real (0)','fake (1)'])
    ax.legend(loc="upper right")
    fig.tight_layout()
    plt.savefig(f"{prefix}_confidence_scatter.png", dpi=300)
    plt.show()
    plt.close()

# -------------------------------------------------------------------
# End-to-end single-video inference
# -------------------------------------------------------------------
def infer_video(path, model, predictor_path, window_s, fps_fallback,
                faces, img_size, threshold, visualize=False):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or fps_fallback
    win = int(window_s * fps)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    pbar = tqdm(total=total_frames, desc=os.path.basename(path), unit="frame")

    detector  = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(predictor_path)
    sp        = SignalProcessor()
    fp        = FaceProcessor(predictor_path)

    trackers, missing = {}, {}
    next_id = 0
    landmarks_dict = {}
    buffers = {}
    last_pred = {}
    frame_idx = 0
    device = next(model.parameters()).device
    base = os.path.splitext(os.path.basename(path))[0]

    sample_ids, scores, labels = [], [], []

    while True:
        ret, frame = cap.read()
        if not ret: break
        pbar.update(1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if frame_idx % DETECT_EVERY_N_FRAMES==0 or not trackers:
            dets = sorted(detector(gray,1), key=lambda r:r.left())
            matches, trackers, missing, next_id = assign_face_ids(dets, trackers, missing, next_id)
            for di, det in enumerate(dets):
                fid = matches[di]
                shape = predictor(gray, det)
                pts = np.array([[p.x, p.y] for p in shape.parts()])
                landmarks_dict[fid] = pts
        else:
            fid_list = list(trackers.keys())
            dets = [trackers[fid] for fid in fid_list]
            matches = {di: fid_list[di] for di in range(len(fid_list))}
            for fid in fid_list:
                missing[fid] = missing.get(fid,0)+1

        if visualize:
            disp = frame.copy()
            for fid, pts in landmarks_dict.items():
                disp = fp.draw_refined_rois(disp, pts, draw_subregions=True)
                x_min,y_min=int(pts[:,0].min()),int(pts[:,1].min())-10
                cv2.putText(disp,f"Face-{fid}",(x_min,y_min),
                            cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),2)
                if fid in last_pred:
                    col=(0,255,0) if last_pred[fid]=="real" else (0,0,255)
                    cv2.putText(disp,last_pred[fid].upper(),
                                (x_min,y_min-20),
                                cv2.FONT_HERSHEY_SIMPLEX,0.6,col,2)
            cv2.imshow("Overlay",disp)
            if cv2.waitKey(int(1000/fps))&0xFF==ord('q'):
                break

        for fid in matches.values():
            buffers.setdefault(fid,{r:deque(maxlen=win) for r in SUBREGIONS})

        for di, det in enumerate(dets):
            fid=matches[di]
            if faces is not None and fid>=faces: continue
            pts=landmarks_dict[fid]
            f_rois=fp.split_forehead_into_small_rois_from_landmarks(frame,pts) or []
            l_rois=fp.split_left_cheek_into_small_rois_from_landmarks(frame,pts) or []
            r_rois=fp.split_right_cheek_into_small_rois_from_landmarks(frame,pts) or []
            for j,roi in enumerate(f_rois):
                avg=np.mean(cv2.cvtColor(roi,cv2.COLOR_BGR2RGB),axis=(0,1),keepdims=True)
                buffers[fid][f"forehead_sub{j+1}"].append(avg)
            for j,roi in enumerate(l_rois):
                avg=np.mean(cv2.cvtColor(roi,cv2.COLOR_BGR2RGB),axis=(0,1),keepdims=True)
                buffers[fid][f"left_cheek_sub{j+1}"].append(avg)
            for j,roi in enumerate(r_rois):
                avg=np.mean(cv2.cvtColor(roi,cv2.COLOR_BGR2RGB),axis=(0,1),keepdims=True)
                buffers[fid][f"right_cheek_sub{j+1}"].append(avg)

        for fid,deqs in list(buffers.items()):
            if faces is not None and fid>=faces: continue
            if all(len(deqs[r])==win for r in SUBREGIONS):
                idx=frame_idx//win
                sid=f"{base}_win{idx:03d}_face{fid}"
                H,M,_=sp.process_all_sub_regions(sid,deqs,fps,window_s)

                t1=torch.from_numpy(H).unsqueeze(0).unsqueeze(0).float()
                t2=torch.from_numpy(M).unsqueeze(0).unsqueeze(0).float()
                t1=F.interpolate(t1, size=(img_size,img_size),
                                 mode="bilinear",align_corners=False)
                t2=F.interpolate(t2, size=(img_size,img_size),
                                 mode="bilinear",align_corners=False)
                inp=torch.cat([t1,t2],dim=1).to(device)

                with torch.no_grad():
                    _,p=model(inp)
                sc=p.item(); lab=1 if sid.endswith("face1") else 0

                print(f"{sid} -> {'fake' if sc>=threshold else 'real'} ({sc:.4f})")

                sample_ids.append(sid)
                scores.append(sc)
                labels.append(lab)
                last_pred[fid]="fake" if sc>=threshold else "real"
                for buf in deqs.values(): buf.clear()

        frame_idx+=1

    cap.release()
    if visualize: cv2.destroyAllWindows()
    pbar.close()

    return sample_ids, scores, labels

# -------------------------------------------------------------------
# Batch video inference
# -------------------------------------------------------------------
def infer_dir(vdir, model, predictor_path, window_s,
              fps, faces, img_size, threshold, visualize):
    vids=[]; all_ids,all_scores,all_labels = [],[],[]
    for ext in ("*.avi","*.mp4","*.mov"):
        vids.extend(sorted(glob.glob(os.path.join(vdir,ext))))
    for v in tqdm(vids, desc="Batch videos"):
        print(f"\n>>> {v}")
        ids,scores,labels = infer_video(
            v, model, predictor_path,
            window_s, fps, faces,
            img_size, threshold, visualize
        )
        all_ids.extend(ids)
        all_scores.extend(scores)
        all_labels.extend(labels)
    return all_ids, all_scores, all_labels

# -------------------------------------------------------------------
# Heatmap-only folder inference
# -------------------------------------------------------------------
def infer_folder(val_root, model, img_size=256, threshold=0.5):
    pattern=os.path.join(val_root,"**","*_rppg_heatmap.npy")
    files=sorted(glob.glob(pattern,recursive=True))
    device=next(model.parameters()).device
    print(f"[INFO] Found {len(files)} heatmaps.")

    ids,scores,labels = [],[],[]
    for rp in tqdm(files, desc="Heatmaps"):
        cp=rp.replace("rppg_heatmaps","cwt_heatmaps")\
             .replace("_rppg_heatmap.npy","_cwt_heatmap.npy")
        if not os.path.exists(cp): continue
        sid=os.path.basename(rp).replace("_rppg_heatmap.npy","")
        H,M=np.load(rp),np.load(cp)
        t1=torch.from_numpy(H).unsqueeze(0).unsqueeze(0).float()
        t2=torch.from_numpy(M).unsqueeze(0).unsqueeze(0).float()
        t1=F.interpolate(t1,size=(img_size,img_size),mode="bilinear",align_corners=False)
        t2=F.interpolate(t2,size=(img_size,img_size),mode="bilinear",align_corners=False)
        inp=torch.cat([t1,t2],dim=1).to(device)
        with torch.no_grad():
            _,p=model(inp)
        sc=p.item(); lab=1 if sid.endswith("face1") else 0
        ids.append(sid); scores.append(sc); labels.append(lab)
    return ids, scores, labels

# -------------------------------------------------------------------
# CLI
# -------------------------------------------------------------------
if __name__=="__main__":
    p=argparse.ArgumentParser(description="Inference with HybridHeatmapViT")
    p.add_argument("--predictor",    type=str, help="shape_predictor path")
    p.add_argument("--cnn-model",    type=str, required=True)
    p.add_argument("--hybrid-model", type=str, required=True)
    p.add_argument("--video",        type=str)
    p.add_argument("--video-dir",    type=str)
    p.add_argument("--heatmap-dir",  type=str)
    p.add_argument("--window-s",     type=float, default=10.0)
    p.add_argument("--fps",          type=float, default=30.0)
    p.add_argument("--faces",        type=int,   default=None)
    p.add_argument("--img-size",     type=int,   default=256)
    p.add_argument("--threshold",    type=float, default=0.5)
    p.add_argument("--visualize",    action="store_true")
    p.add_argument("--show-plots",   action="store_true")
    args=p.parse_args()

    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=HybridHeatmapViT(
        cnn_pretrained_path=args.cnn_model,
        img_size=args.img_size,
        vit_pretrained=False,
        freeze_cnn=True,
        dropout=0.5
    ).to(device)
    state=torch.load(args.hybrid_model,map_location=device)
    model.load_state_dict(state,strict=False)
    model.eval()

    if args.video:
        if not args.predictor: p.error("--predictor required")
        ids,sc,lab = infer_video(
            args.video, model, args.predictor,
            args.window_s, args.fps, args.faces,
            args.img_size, args.threshold,
            visualize=args.visualize
        )
        plot_metrics(sc, lab, args.threshold, args.show_plots,
                     prefix=os.path.splitext(os.path.basename(args.video))[0])
        plot_confidence_scatter(ids, sc, lab, threshold=args.threshold,
                                prefix="single_video")

    elif args.video_dir:
        if not args.predictor: p.error("--predictor required")
        ids,sc,lab = infer_dir(
            args.video_dir, model, args.predictor,
            args.window_s, args.fps, args.faces,
            args.img_size, args.threshold,
            visualize=args.visualize
        )
        plot_metrics(sc, lab, args.threshold, args.show_plots,
                     prefix="batch_videos")
        plot_confidence_scatter(ids, sc, lab, threshold=args.threshold,
                                prefix="batch_videos")

    elif args.heatmap_dir:
        ids,sc,lab = infer_folder(
            args.heatmap_dir, model,
            img_size=args.img_size,
            threshold=args.threshold
        )
        plot_metrics(sc, lab, args.threshold, args.show_plots,
                     prefix="heatmap_only")
        plot_confidence_scatter(ids, sc, lab, threshold=args.threshold,
                                prefix="heatmap_only")

    else:
        p.error("Specify --video, --video-dir or --heatmap-dir")
