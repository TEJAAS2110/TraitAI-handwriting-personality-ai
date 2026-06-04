"""
Training Pipeline with K-Fold Cross-Validation
================================================
Two-phase training strategy with progressive unfreezing.
"""

import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, mean_absolute_error, r2_score
from pathlib import Path
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from model.architecture import HandwritingPersonalityModel, MultiTaskLoss, create_model
from preprocessing.dataset import HandwritingDataset, create_dataloaders


TRAITS = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']


class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
    
    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss, total_reg, total_cls = 0, 0, 0
    
    for images, reg_targets, cls_targets in dataloader:
        images = images.to(device)
        reg_targets = reg_targets.to(device)
        cls_targets = cls_targets.to(device)
        
        optimizer.zero_grad()
        reg_pred, cls_pred = model(images)
        loss, reg_loss, cls_loss = criterion(reg_pred, reg_targets, cls_pred, cls_targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        total_reg += reg_loss.item()
        total_cls += cls_loss.item()
    
    n = len(dataloader)
    return total_loss / n, total_reg / n, total_cls / n


@torch.no_grad()
def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss, total_reg, total_cls = 0, 0, 0
    all_reg_preds, all_reg_targets = [], []
    all_cls_preds, all_cls_targets = [], []
    
    for images, reg_targets, cls_targets in dataloader:
        images = images.to(device)
        reg_targets = reg_targets.to(device)
        cls_targets = cls_targets.to(device)
        
        reg_pred, cls_pred = model(images)
        loss, reg_loss, cls_loss = criterion(reg_pred, reg_targets, cls_pred, cls_targets)
        
        total_loss += loss.item()
        total_reg += reg_loss.item()
        total_cls += cls_loss.item()
        
        all_reg_preds.append(reg_pred.cpu().numpy())
        all_reg_targets.append(reg_targets.cpu().numpy())
        all_cls_preds.append(cls_pred.argmax(dim=-1).cpu().numpy())
        all_cls_targets.append(cls_targets.cpu().numpy())
    
    n = len(dataloader)
    reg_preds = np.concatenate(all_reg_preds)
    reg_targets = np.concatenate(all_reg_targets)
    cls_preds = np.concatenate(all_cls_preds)
    cls_targets = np.concatenate(all_cls_targets)
    
    # Compute metrics per trait
    metrics = {}
    for i, trait in enumerate(TRAITS):
        metrics[f'{trait}_mae'] = mean_absolute_error(reg_targets[:, i], reg_preds[:, i])
        metrics[f'{trait}_r2'] = r2_score(reg_targets[:, i], reg_preds[:, i]) if len(reg_targets) > 1 else 0
        metrics[f'{trait}_f1'] = f1_score(cls_targets[:, i], cls_preds[:, i], average='weighted', zero_division=0)
    
    metrics['avg_mae'] = np.mean([metrics[f'{t}_mae'] for t in TRAITS])
    metrics['avg_r2'] = np.mean([metrics[f'{t}_r2'] for t in TRAITS])
    metrics['avg_f1'] = np.mean([metrics[f'{t}_f1'] for t in TRAITS])
    
    return total_loss / n, total_reg / n, total_cls / n, metrics


def train_fold(fold, model, train_loader, val_loader, device, save_dir,
               phase1_epochs=10, phase2_epochs=20, patience=5):
    """Train one fold with 2-phase strategy."""
    print(f"\n{'='*60}")
    print(f"  FOLD {fold + 1}")
    print(f"{'='*60}")
    
    criterion = MultiTaskLoss(alpha=0.6, beta=0.4)
    best_val_loss = float('inf')
    best_metrics = {}
    history = []
    
    # ==================== PHASE 1: Frozen Backbone ====================
    print(f"\n  Phase 1: Training heads only (backbone frozen)")
    model.freeze_backbone()
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3, weight_decay=1e-2
    )
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=1)
    early_stop = EarlyStopping(patience=patience)
    
    for epoch in range(phase1_epochs):
        train_loss, train_reg, train_cls = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_reg, val_cls, metrics = validate(model, val_loader, criterion, device)
        scheduler.step()
        
        history.append({'epoch': epoch + 1, 'phase': 1, 'train_loss': train_loss, 'val_loss': val_loss, **metrics})
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_metrics = metrics.copy()
            torch.save(model.state_dict(), save_dir / f'best_fold{fold}.pth')
        
        print(f"    Ep {epoch+1:2d} | T:{train_loss:.4f} V:{val_loss:.4f} | "
              f"MAE:{metrics['avg_mae']:.4f} R²:{metrics['avg_r2']:.4f} F1:{metrics['avg_f1']:.4f}")
        
        early_stop(val_loss)
        if early_stop.early_stop:
            print(f"    Early stopping at epoch {epoch + 1}")
            break
    
    # ==================== PHASE 2: Fine-tune Backbone ====================
    print(f"\n  Phase 2: Fine-tuning last 3 backbone blocks")
    model.load_state_dict(torch.load(save_dir / f'best_fold{fold}.pth', weights_only=True))
    model.unfreeze_backbone(num_blocks=3)
    
    optimizer = AdamW(model.get_param_groups(backbone_lr=1e-5, head_lr=5e-4), weight_decay=1e-2)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=1)
    early_stop = EarlyStopping(patience=patience)
    
    for epoch in range(phase2_epochs):
        train_loss, train_reg, train_cls = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_reg, val_cls, metrics = validate(model, val_loader, criterion, device)
        scheduler.step()
        
        epoch_num = phase1_epochs + epoch + 1
        history.append({'epoch': epoch_num, 'phase': 2, 'train_loss': train_loss, 'val_loss': val_loss, **metrics})
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_metrics = metrics.copy()
            torch.save(model.state_dict(), save_dir / f'best_fold{fold}.pth')
        
        print(f"    Ep {epoch_num:2d} | T:{train_loss:.4f} V:{val_loss:.4f} | "
              f"MAE:{metrics['avg_mae']:.4f} R²:{metrics['avg_r2']:.4f} F1:{metrics['avg_f1']:.4f}")
        
        early_stop(val_loss)
        if early_stop.early_stop:
            print(f"    Early stopping at epoch {epoch_num}")
            break
    
    return best_metrics, history


def train_kfold(csv_path, data_root, save_dir, k=5, batch_size=16,
                augmentation_factor=6, phase1_epochs=10, phase2_epochs=20):
    """Full K-Fold cross-validation training."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n  Device: {device}")
    
    df = pd.read_csv(csv_path)
    
    # Create stratification labels based on dominant trait level
    strat_labels = df[['openness', 'conscientiousness', 'extraversion',
                       'agreeableness', 'neuroticism']].mean(axis=1)
    strat_labels = pd.cut(strat_labels, bins=3, labels=[0, 1, 2]).astype(int)
    
    kfold = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    
    all_metrics = []
    all_histories = []
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(df, strat_labels)):
        model = create_model(pretrained=True, dropout=0.4).to(device)
        
        train_loader, val_loader = create_dataloaders(
            csv_path=csv_path, data_root=data_root,
            train_indices=train_idx.tolist(), val_indices=val_idx.tolist(),
            batch_size=batch_size, augmentation_factor=augmentation_factor,
        )
        
        metrics, history = train_fold(
            fold, model, train_loader, val_loader, device, save_dir,
            phase1_epochs=phase1_epochs, phase2_epochs=phase2_epochs,
        )
        
        all_metrics.append(metrics)
        all_histories.append(history)
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"  K-FOLD CROSS-VALIDATION RESULTS")
    print(f"{'='*60}")
    
    for trait in TRAITS:
        maes = [m[f'{trait}_mae'] for m in all_metrics]
        r2s = [m[f'{trait}_r2'] for m in all_metrics]
        f1s = [m[f'{trait}_f1'] for m in all_metrics]
        print(f"  {trait.capitalize():20s}: MAE={np.mean(maes):.4f}±{np.std(maes):.4f} | "
              f"R²={np.mean(r2s):.4f}±{np.std(r2s):.4f} | F1={np.mean(f1s):.4f}±{np.std(f1s):.4f}")
    
    avg_maes = [m['avg_mae'] for m in all_metrics]
    avg_r2s = [m['avg_r2'] for m in all_metrics]
    avg_f1s = [m['avg_f1'] for m in all_metrics]
    print(f"\n  OVERALL: MAE={np.mean(avg_maes):.4f} | R²={np.mean(avg_r2s):.4f} | F1={np.mean(avg_f1s):.4f}")
    
    # Save results
    results = {'fold_metrics': all_metrics, 'histories': all_histories}
    with open(save_dir / 'training_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    return all_metrics, all_histories


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='data/dataset.csv')
    parser.add_argument('--data-root', default='.')
    parser.add_argument('--save-dir', default='weights')
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--aug-factor', type=int, default=6)
    args = parser.parse_args()
    
    train_kfold(args.csv, args.data_root, args.save_dir,
                k=args.folds, batch_size=args.batch_size,
                augmentation_factor=args.aug_factor)
