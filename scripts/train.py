#!/usr/bin/env python3
"""
Main training script for Audio Digit Classification.
Uses the organized project structure with configuration management.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import matplotlib.pyplot as plt
import time
import logging
from datetime import datetime

from models import DigitClassifier, count_parameters, get_model_size_mb
from data import create_data_loaders
from utils import AudioProcessor
from config import (
    TRAINING_CONFIG, AUDIO_CONFIG, MODEL_CONFIG, 
    CHECKPOINTS_DIR, LOGS_DIR, PLOTS_DIR, create_directories
)

# Set up logging
def setup_logging():
    """Set up logging configuration."""
    log_file = LOGS_DIR / f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

class Trainer:
    """Enhanced trainer class with comprehensive logging and monitoring."""
    
    def __init__(self, model, train_loader, test_loader, device):
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        
        # Initialize optimizer and scheduler
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=TRAINING_CONFIG["learning_rate"],
            weight_decay=TRAINING_CONFIG["weight_decay"]
        )
        
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            patience=TRAINING_CONFIG["lr_scheduler_patience"],
            factor=TRAINING_CONFIG["lr_scheduler_factor"],
            min_lr=TRAINING_CONFIG["min_lr"]
        )
        
        self.criterion = nn.CrossEntropyLoss()
        
        # Training history
        self.train_losses = []
        self.test_losses = []
        self.train_accuracies = []
        self.test_accuracies = []
        self.learning_rates = []
        
        # Best model tracking
        self.best_accuracy = 0.0
        self.best_epoch = 0
        self.patience_counter = 0
        
        self.logger = logging.getLogger(__name__)
    
    def train_epoch(self, epoch):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(self.train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += target.size(0)
            
            if batch_idx % 10 == 0:
                self.logger.info(f'Epoch {epoch}, Batch {batch_idx}/{len(self.train_loader)}, '
                               f'Loss: {loss.item():.4f}')
        
        accuracy = 100. * correct / total
        avg_loss = total_loss / len(self.train_loader)
        
        return avg_loss, accuracy
    
    def test_epoch(self):
        """Test the model."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                loss = self.criterion(output, target)
                
                total_loss += loss.item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += target.size(0)
        
        accuracy = 100. * correct / total
        avg_loss = total_loss / len(self.test_loader)
        
        return avg_loss, accuracy
    
    def save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_accuracy': self.best_accuracy,
            'train_losses': self.train_losses,
            'test_losses': self.test_losses,
            'train_accuracies': self.train_accuracies,
            'test_accuracies': self.test_accuracies,
            'learning_rates': self.learning_rates,
            'config': {
                'training': TRAINING_CONFIG,
                'audio': AUDIO_CONFIG,
                'model': MODEL_CONFIG
            }
        }
        
        # Save regular checkpoint
        checkpoint_path = CHECKPOINTS_DIR / f"checkpoint_epoch_{epoch}.pth"
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = CHECKPOINTS_DIR / "best_model.pth"
            torch.save(checkpoint, best_path)
            self.logger.info(f"New best model saved with accuracy: {self.best_accuracy:.2f}%")
    
    def plot_training_history(self):
        """Plot training history."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        epochs = range(1, len(self.train_losses) + 1)
        
        # Training and test loss
        ax1.plot(epochs, self.train_losses, 'b-', label='Training Loss')
        ax1.plot(epochs, self.test_losses, 'r-', label='Test Loss')
        ax1.set_title('Training and Test Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Training and test accuracy
        ax2.plot(epochs, self.train_accuracies, 'b-', label='Training Accuracy')
        ax2.plot(epochs, self.test_accuracies, 'r-', label='Test Accuracy')
        ax2.set_title('Training and Test Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True)
        
        # Learning rate
        ax3.plot(epochs, self.learning_rates, 'g-', label='Learning Rate')
        ax3.set_title('Learning Rate Schedule')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Learning Rate')
        ax3.legend()
        ax3.grid(True)
        ax3.set_yscale('log')
        
        # Accuracy difference (overfitting detection)
        acc_diff = [train - test for train, test in zip(self.train_accuracies, self.test_accuracies)]
        ax4.plot(epochs, acc_diff, 'm-', label='Train-Test Accuracy Difference')
        ax4.set_title('Overfitting Detection')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Accuracy Difference (%)')
        ax4.legend()
        ax4.grid(True)
        ax4.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        plot_path = PLOTS_DIR / f"training_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Training history plot saved to: {plot_path}")
    
    def train(self):
        """Main training loop."""
        self.logger.info("Starting training...")
        self.logger.info(f"Model parameters: {count_parameters(self.model):,}")
        self.logger.info(f"Model size: {get_model_size_mb(self.model):.2f} MB")
        
        start_time = time.time()
        
        for epoch in range(1, TRAINING_CONFIG["num_epochs"] + 1):
            # Training
            train_loss, train_acc = self.train_epoch(epoch)
            
            # Testing
            test_loss, test_acc = self.test_epoch()
            
            # Update learning rate
            self.scheduler.step(test_acc)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Store history
            self.train_losses.append(train_loss)
            self.test_losses.append(test_loss)
            self.train_accuracies.append(train_acc)
            self.test_accuracies.append(test_acc)
            self.learning_rates.append(current_lr)
            
            # Log progress
            self.logger.info(f'Epoch {epoch}/{TRAINING_CONFIG["num_epochs"]}:')
            self.logger.info(f'  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            self.logger.info(f'  Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%')
            self.logger.info(f'  Learning Rate: {current_lr:.6f}')
            
            # Check for best model
            is_best = test_acc > self.best_accuracy
            if is_best:
                self.best_accuracy = test_acc
                self.best_epoch = epoch
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # Save checkpoint
            self.save_checkpoint(epoch, is_best)
            
            # Early stopping
            if self.patience_counter >= TRAINING_CONFIG["early_stopping_patience"]:
                self.logger.info(f"Early stopping triggered after {epoch} epochs")
                break
        
        training_time = time.time() - start_time
        self.logger.info(f"Training completed in {training_time/60:.2f} minutes")
        self.logger.info(f"Best test accuracy: {self.best_accuracy:.2f}% (epoch {self.best_epoch})")
        
        # Plot training history
        self.plot_training_history()
        
        return self.best_accuracy

def main():
    """Main function."""
    # Create directories
    create_directories()
    
    # Setup logging
    logger = setup_logging()
    logger.info("=" * 50)
    logger.info("Audio Digit Classification Training")
    logger.info("=" * 50)
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Create data loaders
    logger.info("Creating data loaders...")
    train_loader, test_loader = create_data_loaders(
        batch_size=TRAINING_CONFIG["batch_size"],
        test_size=TRAINING_CONFIG["test_size"],
        augment=True,
        num_workers=0  # Use 0 for Windows compatibility
    )
    
    # Create model
    logger.info("Creating model...")
    model = DigitClassifier(
        n_mels=AUDIO_CONFIG["n_mels"],
        n_classes=MODEL_CONFIG["num_classes"],
        dropout_rate=MODEL_CONFIG["dropout_rate"]
    ).to(device)
    
    # Create trainer
    trainer = Trainer(model, train_loader, test_loader, device)
    
    # Train model
    best_accuracy = trainer.train()
    
    logger.info("=" * 50)
    logger.info("Training Summary:")
    logger.info(f"Best test accuracy: {best_accuracy:.2f}%")
    logger.info(f"Model saved to: {CHECKPOINTS_DIR / 'best_model.pth'}")
    logger.info(f"Training history saved to: {PLOTS_DIR}")
    logger.info("=" * 50)

if __name__ == "__main__":
    main()
