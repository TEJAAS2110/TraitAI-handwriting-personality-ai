"""
Google Colab Training Script
=============================
Copy this entire script into a Google Colab notebook cell.
Make sure to upload your dataset first.

Usage in Colab:
1. Upload data/dataset.csv and data/handwriting/ folder
2. Run this script
3. Download weights/best_fold0.pth when done
"""

# ============ CELL 1: Install Dependencies ============
# !pip install torch torchvision timm albumentations scikit-learn tqdm

import os, json, cv2, numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, mean_absolute_error, r2_score
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm.auto import tqdm
from pathlib import Path

TRAITS = ['openness','conscientiousness','extraversion','agreeableness','neuroticism']
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")

# ============ CELL 2: Dataset ============
class HandwritingDataset(Dataset):
    LEVEL_MAP = {'Low':0,'Medium':1,'High':2}
    def __init__(self, df, data_root, transform=None, aug_factor=1):
        self.df = df.reset_index(drop=True)
        self.data_root = Path(data_root)
        self.aug_factor = aug_factor
        self.transform = transform or A.Compose([
            A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
            ToTensorV2()
        ])
    def __len__(self): return len(self.df) * self.aug_factor
    def __getitem__(self, idx):
        row = self.df.iloc[idx % len(self.df)]
        img = cv2.imread(str(self.data_root / row['handwriting_path']))
        if img is None: img = np.full((224,224,3),255,dtype=np.uint8)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        binary = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,15,10)
        h,w = binary.shape[:2]; scale = 224/max(h,w)
        resized = cv2.resize(binary,(int(w*scale),int(h*scale)))
        canvas = np.full((224,224),255,dtype=np.uint8)
        yoff,xoff = (224-resized.shape[0])//2,(224-resized.shape[1])//2
        canvas[yoff:yoff+resized.shape[0],xoff:xoff+resized.shape[1]] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)
        transformed = self.transform(image=rgb)
        image = transformed['image']
        reg = torch.tensor([row[t]/100.0 for t in TRAITS], dtype=torch.float32)
        cls = torch.tensor([self.LEVEL_MAP.get(row[f'{t}_level'],1) for t in TRAITS], dtype=torch.long)
        return image, reg, cls

train_aug = A.Compose([
    A.Rotate(limit=5, border_mode=cv2.BORDER_CONSTANT, value=255, p=0.5),
    A.ElasticTransform(alpha=20, sigma=5, border_mode=cv2.BORDER_CONSTANT, value=255, p=0.3),
    A.Perspective(scale=(0.02,0.05), pad_mode=cv2.BORDER_CONSTANT, pad_val=255, p=0.3),
    A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
    A.GaussNoise(var_limit=(5.0,25.0), p=0.3),
    A.GaussianBlur(blur_limit=(1,3), p=0.2),
    A.CoarseDropout(max_holes=3,max_height=15,max_width=15,min_holes=1,min_height=5,min_width=5,fill_value=255,p=0.2),
    A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ToTensorV2()
])

val_aug = A.Compose([
    A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ToTensorV2()
])

# ============ CELL 3: Model ============
class PersonalityModel(nn.Module):
    def __init__(self, dropout=0.4):
        super().__init__()
        self.backbone = timm.create_model('efficientnet_b0', pretrained=True, num_classes=0)
        nf = self.backbone.num_features
        self.shared = nn.Sequential(
            nn.Linear(nf,512),nn.BatchNorm1d(512),nn.ReLU(True),nn.Dropout(dropout),
            nn.Linear(512,256),nn.BatchNorm1d(256),nn.ReLU(True),nn.Dropout(dropout*0.75))
        self.reg_head = nn.Sequential(nn.Linear(256,128),nn.ReLU(True),nn.Dropout(0.2),nn.Linear(128,5),nn.Sigmoid())
        self.cls_head = nn.Sequential(nn.Linear(256,128),nn.ReLU(True),nn.Dropout(0.2),nn.Linear(128,15))
    def forward(self, x):
        f = self.backbone(x); s = self.shared(f)
        return self.reg_head(s), self.cls_head(s).view(-1,5,3)
    def freeze_backbone(self):
        for p in self.backbone.parameters(): p.requires_grad = False
    def unfreeze_last_blocks(self, n=3):
        for p in self.backbone.parameters(): p.requires_grad = False
        blocks = list(self.backbone.blocks)
        for i in range(max(0,len(blocks)-n), len(blocks)):
            for p in blocks[i].parameters(): p.requires_grad = True
        if hasattr(self.backbone,'conv_head'):
            for p in self.backbone.conv_head.parameters(): p.requires_grad = True
        if hasattr(self.backbone,'bn2'):
            for p in self.backbone.bn2.parameters(): p.requires_grad = True

# ============ CELL 4: Training ============
def train_epoch(model, loader, criterion_reg, criterion_cls, optimizer, alpha=0.6):
    model.train(); total=0
    for imgs, reg_t, cls_t in loader:
        imgs,reg_t,cls_t = imgs.to(DEVICE),reg_t.to(DEVICE),cls_t.to(DEVICE)
        optimizer.zero_grad()
        rp,cp = model(imgs)
        loss = alpha*criterion_reg(rp,reg_t) + (1-alpha)*criterion_cls(cp.reshape(-1,3),cls_t.reshape(-1))
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
        total += loss.item()
    return total/len(loader)

@torch.no_grad()
def evaluate(model, loader, alpha=0.6):
    model.eval()
    criterion_reg, criterion_cls = nn.SmoothL1Loss(), nn.CrossEntropyLoss()
    rp_all,rt_all,cp_all,ct_all = [],[],[],[]
    total=0
    for imgs, reg_t, cls_t in loader:
        imgs,reg_t,cls_t = imgs.to(DEVICE),reg_t.to(DEVICE),cls_t.to(DEVICE)
        rp,cp = model(imgs)
        loss = alpha*criterion_reg(rp,reg_t)+(1-alpha)*criterion_cls(cp.reshape(-1,3),cls_t.reshape(-1))
        total+=loss.item()
        rp_all.append(rp.cpu().numpy()); rt_all.append(reg_t.cpu().numpy())
        cp_all.append(cp.argmax(-1).cpu().numpy()); ct_all.append(cls_t.cpu().numpy())
    rp,rt = np.concatenate(rp_all),np.concatenate(rt_all)
    cp,ct = np.concatenate(cp_all),np.concatenate(ct_all)
    metrics = {}
    for i,t in enumerate(TRAITS):
        metrics[f'{t}_mae'] = mean_absolute_error(rt[:,i],rp[:,i])
        metrics[f'{t}_r2'] = r2_score(rt[:,i],rp[:,i]) if len(rt)>1 else 0
        metrics[f'{t}_f1'] = f1_score(ct[:,i],cp[:,i],average='weighted',zero_division=0)
    metrics['avg_mae'] = np.mean([metrics[f'{t}_mae'] for t in TRAITS])
    metrics['avg_r2'] = np.mean([metrics[f'{t}_r2'] for t in TRAITS])
    metrics['avg_f1'] = np.mean([metrics[f'{t}_f1'] for t in TRAITS])
    return total/len(loader), metrics

# ============ CELL 5: Run Training ============
def run_training(csv_path='data/dataset.csv', data_root='.', save_dir='weights',
                 k=5, batch_size=16, aug_factor=6, p1_epochs=10, p2_epochs=20):
    os.makedirs(save_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    strat = pd.cut(df[TRAITS].mean(axis=1), bins=3, labels=[0,1,2]).astype(int)
    kfold = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    all_metrics = []
    
    for fold, (tr_idx, va_idx) in enumerate(kfold.split(df, strat)):
        print(f"\n{'='*50}\nFOLD {fold+1}/{k}\n{'='*50}")
        model = PersonalityModel().to(DEVICE)
        tr_loader = DataLoader(HandwritingDataset(df.iloc[tr_idx],data_root,train_aug,aug_factor),
                               batch_size=batch_size,shuffle=True,num_workers=2,pin_memory=True,drop_last=True)
        va_loader = DataLoader(HandwritingDataset(df.iloc[va_idx],data_root,val_aug,1),
                               batch_size=batch_size,shuffle=False,num_workers=2,pin_memory=True)
        
        criterion_reg, criterion_cls = nn.SmoothL1Loss(), nn.CrossEntropyLoss()
        best_loss = float('inf')
        
        # Phase 1: Frozen backbone
        print("Phase 1: Training heads (backbone frozen)")
        model.freeze_backbone()
        opt = AdamW(filter(lambda p:p.requires_grad, model.parameters()), lr=1e-3, weight_decay=1e-2)
        sched = CosineAnnealingWarmRestarts(opt, T_0=5)
        patience_counter = 0
        for ep in range(p1_epochs):
            tl = train_epoch(model, tr_loader, criterion_reg, criterion_cls, opt)
            vl, m = evaluate(model, va_loader)
            sched.step()
            if vl < best_loss:
                best_loss = vl; patience_counter = 0
                torch.save(model.state_dict(), f'{save_dir}/best_fold{fold}.pth')
            else: patience_counter += 1
            print(f"  Ep{ep+1:2d} T:{tl:.4f} V:{vl:.4f} MAE:{m['avg_mae']:.4f} R²:{m['avg_r2']:.4f} F1:{m['avg_f1']:.4f}")
            if patience_counter >= 5: print("  Early stop"); break
        
        # Phase 2: Fine-tune
        print("Phase 2: Fine-tuning backbone")
        model.load_state_dict(torch.load(f'{save_dir}/best_fold{fold}.pth', weights_only=True))
        model.unfreeze_last_blocks(3)
        opt = AdamW([{'params':model.backbone.parameters(),'lr':1e-5},
                     {'params':model.shared.parameters(),'lr':5e-4},
                     {'params':model.reg_head.parameters(),'lr':5e-4},
                     {'params':model.cls_head.parameters(),'lr':5e-4}], weight_decay=1e-2)
        sched = CosineAnnealingWarmRestarts(opt, T_0=5)
        patience_counter = 0
        for ep in range(p2_epochs):
            tl = train_epoch(model, tr_loader, criterion_reg, criterion_cls, opt)
            vl, m = evaluate(model, va_loader)
            sched.step()
            if vl < best_loss:
                best_loss = vl; patience_counter = 0
                torch.save(model.state_dict(), f'{save_dir}/best_fold{fold}.pth')
            else: patience_counter += 1
            print(f"  Ep{p1_epochs+ep+1:2d} T:{tl:.4f} V:{vl:.4f} MAE:{m['avg_mae']:.4f} R²:{m['avg_r2']:.4f} F1:{m['avg_f1']:.4f}")
            if patience_counter >= 5: print("  Early stop"); break
        
        # Final eval
        model.load_state_dict(torch.load(f'{save_dir}/best_fold{fold}.pth', weights_only=True))
        _, best_m = evaluate(model, va_loader)
        all_metrics.append(best_m)
        print(f"\n  Best: MAE={best_m['avg_mae']:.4f} R²={best_m['avg_r2']:.4f} F1={best_m['avg_f1']:.4f}")
    
    # Summary
    print(f"\n{'='*50}\nFINAL RESULTS\n{'='*50}")
    for t in TRAITS:
        maes=[m[f'{t}_mae'] for m in all_metrics]
        r2s=[m[f'{t}_r2'] for m in all_metrics]
        f1s=[m[f'{t}_f1'] for m in all_metrics]
        print(f"  {t:20s}: MAE={np.mean(maes):.4f} R²={np.mean(r2s):.4f} F1={np.mean(f1s):.4f}")
    print(f"\n  OVERALL: MAE={np.mean([m['avg_mae'] for m in all_metrics]):.4f} "
          f"R²={np.mean([m['avg_r2'] for m in all_metrics]):.4f} "
          f"F1={np.mean([m['avg_f1'] for m in all_metrics]):.4f}")
    
    with open(f'{save_dir}/results.json','w') as f:
        json.dump(all_metrics, f, indent=2, default=str)

# Run it!
if __name__ == '__main__':
    run_training()
