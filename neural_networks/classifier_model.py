#%%
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

def visualize_switching(time_steps, si_waveform, sic_waveform):
    
    plt.figure(figsize=(10, 6))
    
    
    plt.plot(time_steps, si_waveform, 'b-', linewidth=2, label='Silicon (Si) - Slow Decay')
    
    plt.plot(time_steps, sic_waveform, 'r-', linewidth=2, label='Silicon Carbide (SiC) - Fast Decay')
    
    plt.title("Switching Transient Comparison: Si vs. SiC", fontsize=14)
    plt.xlabel("Time (ns)", fontsize=12)
    plt.ylabel("Voltage (V)", fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend()
    
   
    plt.annotate('Lower Switching Loss (Higher dV/dt)', xy=(5, 100), xytext=(30, 250),
                 arrowprops=dict(facecolor='black', shrink=0.05))
    plt.savefig('results/sic_switching_transient.png.png', dpi=300, bbox_inches='tight')
    plt.show()

def train_classifier():
    print("1. Loading Switching Waveform Data...")
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data_engine', 'sic_waveforms.csv')
    
    if not os.path.exists(data_path):
        print(f"Error: Run sic_physics.py first!")
        return

    df = pd.read_csv(data_path)
    X = df.drop(columns=['Sample_ID', 'Material_Label']).values
    y = df['Material_Label'].values

    
    si_example = X[y == 0][0]  
    sic_example = X[y == 1][0] 
    time_steps = np.linspace(0, 100, 50)
    
    visualize_switching(time_steps, si_example, sic_example)

    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print("2. Training Deep Neural Network Classifier...")
    clf = MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', max_iter=500, random_state=42)
    clf.fit(X_train, y_train)

    predictions = clf.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    
    print(f"--- AI CLASSIFICATION RESULTS ---")
    print(f"Model Accuracy on unseen waveforms: {acc * 100:.2f}%\n")

if __name__ == "__main__":
    train_classifier()