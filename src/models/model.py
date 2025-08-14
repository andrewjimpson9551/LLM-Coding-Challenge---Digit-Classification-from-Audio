import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

class DigitClassifier(nn.Module):
    """
    Lightweight CNN for digit classification from mel-spectrograms.
    
    Architecture:
    - 3 convolutional layers with batch normalization and dropout
    - Global average pooling
    - 2 fully connected layers
    - Output: 10 classes (digits 0-9)
    """
    
    def __init__(self, n_mels: int = 128, n_classes: int = 10, dropout_rate: float = 0.3):
        """
        Initialize the model.
        
        Args:
            n_mels: Number of mel frequency bins
            n_classes: Number of output classes (digits 0-9)
            dropout_rate: Dropout rate for regularization
        """
        super(DigitClassifier, self).__init__()
        
        self.n_mels = n_mels
        self.n_classes = n_classes
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        # Pooling layer
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Fully connected layers
        self.fc1 = nn.Linear(128, 64)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(64, n_classes)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, 1, n_mels, time_frames)
            
        Returns:
            Output tensor of shape (batch_size, n_classes)
        """
        # Add channel dimension if not present
        if x.dim() == 3:
            x = x.unsqueeze(1)  # (batch_size, 1, n_mels, time_frames)
        
        # Convolutional layers with ReLU, batch norm, and max pooling
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)
        
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)
        
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, 2)
        
        # Global average pooling
        x = self.pool(x)
        x = x.view(x.size(0), -1)  # Flatten
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x
    
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Make prediction with probabilities.
        
        Args:
            x: Input tensor
            
        Returns:
            Tuple of (predicted class, probabilities)
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probabilities = F.softmax(logits, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1)
        
        return predicted_class, probabilities
    
    def get_feature_maps(self, x: torch.Tensor) -> dict:
        """
        Extract feature maps from intermediate layers for visualization.
        
        Args:
            x: Input tensor
            
        Returns:
            Dictionary containing feature maps from each layer
        """
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        features = {}
        
        # Layer 1
        x1 = F.relu(self.bn1(self.conv1(x)))
        features['conv1'] = x1
        x1_pool = F.max_pool2d(x1, 2)
        
        # Layer 2
        x2 = F.relu(self.bn2(self.conv2(x1_pool)))
        features['conv2'] = x2
        x2_pool = F.max_pool2d(x2, 2)
        
        # Layer 3
        x3 = F.relu(self.bn3(self.conv3(x2_pool)))
        features['conv3'] = x3
        
        return features

class LightweightDigitClassifier(nn.Module):
    """
    Even more lightweight version for faster inference.
    """
    
    def __init__(self, n_mels: int = 128, n_classes: int = 10):
        super(LightweightDigitClassifier, self).__init__()
        
        self.n_mels = n_mels
        self.n_classes = n_classes
        
        # Simplified architecture
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(32, n_classes)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        
        x = self.fc(x)
        return x

def count_parameters(model: nn.Module) -> int:
    """Count the number of trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_model_size_mb(model: nn.Module) -> float:
    """Get model size in MB."""
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_all_mb = (param_size + buffer_size) / 1024**2
    return size_all_mb
