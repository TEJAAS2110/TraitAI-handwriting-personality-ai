"""
Multi-Task EfficientNet-B0 Model Architecture
==============================================
Dual-head architecture for simultaneous OCEAN regression and H/M/L classification.
"""

import torch
import torch.nn as nn
import timm


class HandwritingPersonalityModel(nn.Module):
    def __init__(self, backbone='efficientnet_b0', pretrained=True,
                 num_traits=5, num_levels=3, dropout_rate=0.4):
        super().__init__()
        self.num_traits = num_traits
        self.num_levels = num_levels
        
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        backbone_features = self.backbone.num_features
        
        self.shared_features = nn.Sequential(
            nn.Linear(backbone_features, 512), nn.BatchNorm1d(512),
            nn.ReLU(inplace=True), nn.Dropout(dropout_rate),
            nn.Linear(512, 256), nn.BatchNorm1d(256),
            nn.ReLU(inplace=True), nn.Dropout(dropout_rate * 0.75),
        )
        
        self.regression_head = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(128, num_traits), nn.Sigmoid(),
        )
        
        self.classification_head = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(128, num_traits * num_levels),
        )
        self._init_heads()
    
    def _init_heads(self):
        for module in [self.shared_features, self.regression_head, self.classification_head]:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None: nn.init.zeros_(m.bias)
                elif isinstance(m, nn.BatchNorm1d):
                    nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
    
    def forward(self, x):
        features = self.backbone(x)
        shared = self.shared_features(features)
        reg_output = self.regression_head(shared)
        cls_output = self.classification_head(shared)
        cls_output = cls_output.view(-1, self.num_traits, self.num_levels)
        return reg_output, cls_output
    
    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self, num_blocks=3):
        for param in self.backbone.parameters():
            param.requires_grad = False
        blocks = list(self.backbone.blocks)
        for i in range(max(0, len(blocks) - num_blocks), len(blocks)):
            for param in blocks[i].parameters():
                param.requires_grad = True
        if hasattr(self.backbone, 'conv_head'):
            for param in self.backbone.conv_head.parameters():
                param.requires_grad = True
        if hasattr(self.backbone, 'bn2'):
            for param in self.backbone.bn2.parameters():
                param.requires_grad = True
    
    def get_param_groups(self, backbone_lr=1e-5, head_lr=1e-3):
        return [
            {'params': self.backbone.parameters(), 'lr': backbone_lr},
            {'params': self.shared_features.parameters(), 'lr': head_lr},
            {'params': self.regression_head.parameters(), 'lr': head_lr},
            {'params': self.classification_head.parameters(), 'lr': head_lr},
        ]


class MultiTaskLoss(nn.Module):
    def __init__(self, alpha=0.6, beta=0.4, class_weights=None):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.regression_loss = nn.SmoothL1Loss()
        self.classification_loss = nn.CrossEntropyLoss(weight=class_weights)
    
    def forward(self, reg_pred, reg_target, cls_pred, cls_target):
        reg_loss = self.regression_loss(reg_pred, reg_target)
        cls_loss = self.classification_loss(cls_pred.reshape(-1, 3), cls_target.reshape(-1))
        total_loss = self.alpha * reg_loss + self.beta * cls_loss
        return total_loss, reg_loss, cls_loss


def create_model(pretrained=True, dropout=0.4):
    model = HandwritingPersonalityModel(dropout_rate=dropout, pretrained=pretrained)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model: {total:,} params ({trainable:,} trainable)")
    return model
