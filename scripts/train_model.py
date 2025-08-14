import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import matplotlib.pyplot as plt
import time
import os
from typing import Dict, List, Tuple

from model import DigitClassifier, count_parameters, get_model_size_mb
from data_loader import create_data_loaders
from audio_utils import AudioProcessor

class Trainer:
    """Training class for digit classification model."""
    
    def __init__(self, model: nn.Module, train_loader, test_loader, 
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize trainer.
        
        Args:
            model: Neural network model
            train_loader: Training data loader
            test_loader: Test data loader
            device: Device to train on
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        
        # Training parameters
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode='max', factor=0.5, patience=5)
        
        # Training history
        self.train_losses = []
        self.test_losses = []
        self.train_accuracies = []
        self.test_accuracies = []
        
        print(f"Training on device: {device}")
        print(f"Model parameters: {count_parameters(model):,}")
        print(f"Model size: {get_model_size_mb(model):.2f} MB")
    
    def train_epoch(self) -> Tuple[float, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (audio, labels) in enumerate(self.train_loader):
            audio, labels = audio.to(self.device), labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(audio)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            if batch_idx % 10 == 0:
                print(f'Batch {batch_idx}/{len(self.train_loader)}, Loss: {loss.item():.4f}')
        
        epoch_loss = total_loss / len(self.train_loader)
        epoch_accuracy = 100 * correct / total
        
        return epoch_loss, epoch_accuracy
    
    def evaluate(self) -> Tuple[float, float]:
        """Evaluate model on test set."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for audio, labels in self.test_loader:
                audio, labels = audio.to(self.device), labels.to(self.device)
                
                outputs = self.model(audio)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        test_loss = total_loss / len(self.test_loader)
        test_accuracy = 100 * correct / total
        
        return test_loss, test_accuracy
    
    def train(self, epochs: int = 50, save_path: str = 'digit_classifier.pth') -> Dict:
        """
        Train the model.
        
        Args:
            epochs: Number of training epochs
            save_path: Path to save the best model
            
        Returns:
            Training history dictionary
        """
        best_accuracy = 0.0
        start_time = time.time()
        
        print(f"Starting training for {epochs} epochs...")
        
        for epoch in range(epochs):
            epoch_start = time.time()
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Evaluate
            test_loss, test_acc = self.evaluate()
            
            # Update learning rate
            self.scheduler.step(test_acc)
            
            # Save history
            self.train_losses.append(train_loss)
            self.test_losses.append(test_loss)
            self.train_accuracies.append(train_acc)
            self.test_accuracies.append(test_acc)
            
            epoch_time = time.time() - epoch_start
            
            print(f'Epoch {epoch+1}/{epochs}:')
            print(f'  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            print(f'  Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%')
            print(f'  Time: {epoch_time:.2f}s')
            print(f'  LR: {self.optimizer.param_groups[0]["lr"]:.6f}')
            print('-' * 50)
            
            # Save best model
            if test_acc > best_accuracy:
                best_accuracy = test_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'test_accuracy': test_acc,
                    'train_accuracy': train_acc,
                }, save_path)
                print(f'New best model saved with {test_acc:.2f}% accuracy!')
        
        total_time = time.time() - start_time
        print(f'Training completed in {total_time/60:.2f} minutes')
        print(f'Best test accuracy: {best_accuracy:.2f}%')
        
        return {
            'train_losses': self.train_losses,
            'test_losses': self.test_losses,
            'train_accuracies': self.train_accuracies,
            'test_accuracies': self.test_accuracies,
            'best_accuracy': best_accuracy
        }
    
    def plot_training_history(self, save_path: str = 'training_history.png'):
        """Plot training history."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss plot
        ax1.plot(self.train_losses, label='Train Loss')
        ax1.plot(self.test_losses, label='Test Loss')
        ax1.set_title('Training and Test Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy plot
        ax2.plot(self.train_accuracies, label='Train Accuracy')
        ax2.plot(self.test_accuracies, label='Test Accuracy')
        ax2.set_title('Training and Test Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

def main():
    """Main training function."""
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Create data loaders
    print("Creating data loaders...")
    train_loader, test_loader = create_data_loaders(
        batch_size=32,
        test_size=0.2,
        augment=True,
        num_workers=0
    )
    
    # Create model
    print("Creating model...")
    model = DigitClassifier(
        n_mels=128,
        n_classes=10,
        dropout_rate=0.3
    )
    
    # Create trainer
    trainer = Trainer(model, train_loader, test_loader)
    
    # Train model
    history = trainer.train(epochs=30, save_path='digit_classifier.pth')
    
    # Plot training history
    trainer.plot_training_history('training_history.png')
    
    # Print final results
    print("\nFinal Results:")
    print(f"Best test accuracy: {history['best_accuracy']:.2f}%")
    print(f"Model saved to: digit_classifier.pth")
    print(f"Training history saved to: training_history.png")

if __name__ == "__main__":
    main()
