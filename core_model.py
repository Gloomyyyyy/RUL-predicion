"""
CNN-BiLSTM RUL Prediction Model
This file contains the core model implementation.
This will be compiled to .pyd file to hide the source code.
"""
import torch
import torch.nn as nn
import numpy as np


class CNN_BiLSTM_RUL(nn.Module):
    """Core CNN-BiLSTM model for RUL prediction"""
    
    def __init__(self, input_size=2560, sequence_length=10,
                 cnn_channels=32, lstm_hidden=64):
        super(CNN_BiLSTM_RUL, self).__init__()
        
        # CNN feature extraction layers
        self.conv1 = nn.Conv1d(1, cnn_channels, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(cnn_channels)
        self.pool1 = nn.MaxPool1d(4)
        
        self.conv2 = nn.Conv1d(cnn_channels, cnn_channels * 2, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(cnn_channels * 2)
        self.pool2 = nn.MaxPool1d(4)
        
        self.cnn_output_dim = cnn_channels * 2
        
        # BiLSTM layers
        self.bilstm = nn.LSTM(
            input_size=self.cnn_output_dim,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        
        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1)
        )
        
        self.relu = nn.ReLU()
    
    def forward(self, x):
        batch_size, seq_len, signal_len = x.shape
        
        # CNN feature extraction
        cnn_out = []
        for i in range(seq_len):
            xi = x[:, i, :].unsqueeze(1)
            xi = self.relu(self.bn1(self.conv1(xi)))
            xi = self.pool1(xi)
            xi = self.relu(self.bn2(self.conv2(xi)))
            xi = self.pool2(xi)
            xi = torch.mean(xi, dim=2)
            cnn_out.append(xi)
        
        cnn_out = torch.stack(cnn_out, dim=1)
        
        # BiLSTM processing
        lstm_out, _ = self.bilstm(cnn_out)
        lstm_last = lstm_out[:, -1, :]
        
        # Output
        out = self.fc(lstm_last)
        
        return out


def create_model():
    """Factory function to create model instance"""
    return CNN_BiLSTM_RUL()
