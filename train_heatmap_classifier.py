# train_heatmap_classifier.py

import os
import glob
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import roc_auc_score

import timm  # for Vision Transformer
from tqdm import tqdm  # progress bar for training

# ──────────────────────────────────────────────────────────────────────────────
# 1) Dataset
# ──────────────────────────────────────────────────────────────────────────────
class HeatmapDataset(Dataset):
    def __init__(self, base_dir, img_size=256):
        """
        Scans:
          <base_dir>/*/data/rppg_heatmaps/*_rppg_heatmap.npy
          <base_dir>/*/data/cwt_heatmaps/*_cwt_heatmap.npy
        Matches by sample ID; labels face0→0 (real), face1→1 (fake).
        """
        cwt_files  = glob.glob(os.path.join(base_dir, "*", "data", "cwt_heatmaps", "*_cwt_heatmap.npy"))
        rppg_files = glob.glob(os.path.join(base_dir, "*", "data", "rppg_heatmaps", "*_rppg_heatmap.npy"))

        samples = {}
        for p in cwt_files:
            sid = os.path.basename(p).replace("_cwt_heatmap.npy", "")
            samples.setdefault(sid, {})['cwt'] = p
        for p in rppg_files:
            sid = os.path.basename(p).replace("_rppg_heatmap.npy", "")
            if sid in samples:
                samples[sid]['rppg'] = p

        self.items = []
        for sid, paths in samples.items():
            if 'cwt' in paths and 'rppg' in paths:
                if sid.endswith("face0"):
                    label = 0
                elif sid.endswith("face1"):
                    label = 1
                else:
                    continue
                self.items.append((paths['rppg'], paths['cwt'], label))

        self.img_size = img_size

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        rppg_path, cwt_path, label = self.items[i]
        H = np.load(rppg_path)   # (regions, frames)
        M = np.load(cwt_path)    # (regions, scales)

        t1 = torch.from_numpy(H).unsqueeze(0).float()
        t2 = torch.from_numpy(M).unsqueeze(0).float()

        t1 = F.interpolate(
            t1.unsqueeze(0),
            size=(self.img_size, self.img_size),
            mode="bilinear", align_corners=False
        ).squeeze(0)
        t2 = F.interpolate(
            t2.unsqueeze(0),
            size=(self.img_size, self.img_size),
            mode="bilinear", align_corners=False
        ).squeeze(0)

        x = torch.cat([t1, t2], dim=0)
        return x, torch.tensor(label, dtype=torch.float32)

# ──────────────────────────────────────────────────────────────────────────────
# 2) Existing CNN encoder
# ──────────────────────────────────────────────────────────────────────────────
class HeatmapNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, x):
        return self.encoder(x).view(x.size(0), -1)  # → (B, 64)

# ──────────────────────────────────────────────────────────────────────────────
# 3) Hybrid CNN + ViT with timm + dropout
# ──────────────────────────────────────────────────────────────────────────────
class HybridHeatmapViT(nn.Module):
    def __init__(self,
                 cnn_pretrained_path: str,
                 img_size: int = 256,
                 vit_pretrained: bool = True,
                 freeze_cnn: bool = True,
                 dropout: float = 0.5):
        super().__init__()

        # --- 1) CNN branch ---
        self.cnn = HeatmapNet()
        self.cnn.encoder.load_state_dict(torch.load(cnn_pretrained_path, weights_only=True), strict=False)
        if freeze_cnn:
            for p in self.cnn.encoder.parameters():
                p.requires_grad = False
        cnn_dim = 64

        # --- 2) ViT branch via timm ---
        self.vit = timm.create_model(
            "vit_base_patch16_224",
            pretrained=vit_pretrained,
            in_chans=2,
            num_classes=0,
            img_size=img_size
        )
        vit_dim = self.vit.num_features  # typically 768

        # --- 3) Fusion head with dropout ---
        self.dropout = nn.Dropout(dropout)
        self.fusion = nn.Sequential(
            nn.LayerNorm(cnn_dim + vit_dim),
            nn.Linear(cnn_dim + vit_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        f_cnn = self.cnn(x)            # → (B, 64)
        f_vit = self.vit(x)            # → (B, vit_dim)
        feat  = torch.cat([f_cnn, f_vit], dim=1)
        feat  = self.dropout(feat)
        logit = self.fusion(feat)
        prob  = torch.sigmoid(logit)
        return logit, prob

# ──────────────────────────────────────────────────────────────────────────────
# 4) Training + CLI
# ──────────────────────────────────────────────────────────────────────────────
def train_and_evaluate(args):
    ds = HeatmapDataset(args.base_dir, img_size=args.img_size)
    print(f"Found {len(ds)} samples.", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}", flush=True)

    n_total = len(ds)
    n_test  = int(n_total * args.test_split)
    n_train = n_total - n_test

    train_ds, test_ds = random_split(ds, [n_train, n_test])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size)

    model = HybridHeatmapViT(
        cnn_pretrained_path=args.cnn_model,
        img_size=args.img_size,
        vit_pretrained=True,
        freeze_cnn=True,
        dropout=args.dropout
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr
    )

    model.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", unit="batch")
        for x, y in loop:
            x, y = x.to(device), y.to(device).unsqueeze(1)
            logits, _ = model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            loop.set_postfix(train_loss=loss.item())

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch}/{args.epochs} — Train Loss: {avg_loss:.4f}", flush=True)

    torch.save(model.state_dict(), args.output)
    print(f"\nModel saved to {args.output}", flush=True)

    model.eval()
    all_y, all_p = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            _, probs = model(x)
            all_y.extend(y.tolist())
            # use view(-1) to always get a list, even if batch=1
            all_p.extend(probs.cpu().view(-1).tolist())

    print(f"Test ROC-AUC: {roc_auc_score(all_y, all_p):.4f}", flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Train & evaluate hybrid CNN+ViT on rPPG+CWT heatmaps"
    )
    p.add_argument("--base-dir",   type=str,   required=True, help="Root folder containing */data/…")
    p.add_argument("--cnn-model",  type=str,   required=True, help="Path to pretrained best_model.pth")
    p.add_argument("--epochs",     type=int,   default=30)
    p.add_argument("--batch-size", type=int,   default=16)
    p.add_argument("--img-size",   type=int,   default=256)
    p.add_argument("--lr",         type=float, default=1e-4)
    p.add_argument("--dropout",    type=float, default=0.5)
    p.add_argument("--test-split", type=float, default=0.2)
    p.add_argument("--output",     type=str,   default="hybrid_model.pth")
    args = p.parse_args()

    train_and_evaluate(args)
