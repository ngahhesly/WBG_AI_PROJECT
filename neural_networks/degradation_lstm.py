#%%
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import os
import matplotlib
matplotlib.use('TkAgg') 
import matplotlib.pyplot as plt

class VthPredictorLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, num_layers=2):
        super(VthPredictorLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :]) 
        return out

def run_lstm_prediction():
    print("1. Initializing PyTorch LSTM Network for GaN Degradation...")
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data_engine', 'gan_vth_data.csv')
    
    if not os.path.exists(data_path):
        print("Error: Run gan_physics.py first!")
        return

    df = pd.read_csv(data_path)
    device_data = df[df['Device_ID'] == 0]['Measured_Vth'].values
    
    
    sequence_length = 20
    X_seq = torch.FloatTensor(device_data[:sequence_length].copy()).view(1, sequence_length, 1)
    
    model = VthPredictorLSTM()
    
    with torch.no_grad():
        prediction = model(X_seq)
        
    print(f"--- PyTorch Architecture Test ---")
    print(f"Input Sequence Shape: {X_seq.shape} (Batch, Time, Features)")
    print(f"Model initialized successfully. Output Prediction: {prediction.item():.4f} V\n")

if __name__ == "__main__":
    run_lstm_prediction()