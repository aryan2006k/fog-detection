"""
Fog Detection Model
Defines CNN using Transfer Learning with ResNet18 pretrained backbone
"""

import torch
import torch.nn as nn
import torchvision.models as models


class FogDetectionModel(nn.Module):
    """
    Transfer Learning based CNN for Fog Detection and Density Estimation
    
    Uses ResNet18 pretrained on ImageNet as backbone
    Output: 
        - Classification: 4 classes (No Fog, Low Fog, Medium Fog, High Fog)
        - Regression: Fog density score (0-1)
    """
    
    def __init__(self, num_classes=4, pretrained=True, dropout_rate=0.5):
        """
        Initialize the model
        
        Args:
            num_classes: Number of fog classification classes (default: 4)
            pretrained: Use ImageNet pretrained weights (default: True)
            dropout_rate: Dropout rate for regularization (default: 0.5)
        """
        super(FogDetectionModel, self).__init__()
        
        # Load pretrained ResNet18
        self.backbone = models.resnet18(weights='DEFAULT' if pretrained else None)
        
        # Get the number of input features for the final layer
        num_features = self.backbone.fc.in_features
        
        # Remove the original classification layer
        self.backbone.fc = nn.Identity()
        
        # Classification head - predicts fog class (No Fog, Low Fog, Medium Fog, High Fog)
        self.classification_head = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(num_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes)
        )
        
        # Regression head - predicts fog density (0-1)
        self.regression_head = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(num_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
            nn.Sigmoid()  # Output between 0 and 1
        )
        
        self.num_classes = num_classes
        
    def forward(self, x):
        """
        Forward pass through the model
        
        Args:
            x: Input tensor of shape (batch_size, 3, height, width)
            
        Returns:
            class_logits: Logits for fog classification
            density_score: Fog density score (0-1)
        """
        # Extract features from backbone
        features = self.backbone(x)
        
        # Classification branch - handle small batch sizes during testing
        if not self.training and features.shape[0] == 1:
            self.classification_head.eval()
        class_logits = self.classification_head(features)
        
        # Regression branch
        if not self.training and features.shape[0] == 1:
            self.regression_head.eval()
        density_score = self.regression_head(features)
        
        return class_logits, density_score
    
    def freeze_backbone(self):
        """Freeze backbone parameters for fine-tuning"""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze backbone parameters"""
        for param in self.backbone.parameters():
            param.requires_grad = True


class MobileNetFogDetectionModel(nn.Module):
    """
    Lightweight Transfer Learning based CNN using MobileNetV2
    Suitable for real-time inference on edge devices
    """
    
    def __init__(self, num_classes=4, pretrained=True, dropout_rate=0.4):
        """
        Initialize the lightweight model
        
        Args:
            num_classes: Number of fog classification classes (default: 4)
            pretrained: Use ImageNet pretrained weights (default: True)
            dropout_rate: Dropout rate for regularization (default: 0.4)
        """
        super(MobileNetFogDetectionModel, self).__init__()
        
        # Load pretrained MobileNetV2
        self.backbone = models.mobilenet_v2(weights='DEFAULT' if pretrained else None)
        
        # Get the number of input features for the final layer
        num_features = self.backbone.classifier[-1].in_features
        
        # Replace classifier
        self.backbone.classifier = nn.Identity()
        
        # Classification head
        self.classification_head = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(num_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, num_classes)
        )
        
        # Regression head
        self.regression_head = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(num_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        self.num_classes = num_classes
        
    def forward(self, x):
        """
        Forward pass through the model
        
        Args:
            x: Input tensor of shape (batch_size, 3, height, width)
            
        Returns:
            class_logits: Logits for fog classification
            density_score: Fog density score (0-1)
        """
        # Extract features from backbone
        features = self.backbone(x)
        
        # Classification branch - handle small batch sizes during testing
        if not self.training and features.shape[0] == 1:
            self.classification_head.eval()
        class_logits = self.classification_head(features)
        
        # Regression branch
        if not self.training and features.shape[0] == 1:
            self.regression_head.eval()
        density_score = self.regression_head(features)
        
        return class_logits, density_score
    
    def freeze_backbone(self):
        """Freeze backbone parameters"""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze backbone parameters"""
        for param in self.backbone.parameters():
            param.requires_grad = True
