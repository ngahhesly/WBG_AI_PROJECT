#%% 
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
import matplotlib
matplotlib.use('TkAgg') 
import matplotlib.pyplot as plt
import os

def visualize_gan_results(time_steps, raw_data, real_params, ai_params):
   
    v_max_real, tau_real, beta_real = real_params
    v_max_ai, tau_ai, beta_ai = ai_params
    
    
    curve_real = v_max_real * (1 - np.exp(-(time_steps / tau_real)**beta_real))
    curve_ai = v_max_ai * (1 - np.exp(-(time_steps / tau_ai)**beta_ai))
    
    
    residuals = raw_data - curve_ai

    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, 
                                   gridspec_kw={'height_ratios': [3, 1]})
    
    
    ax1.scatter(time_steps, raw_data, color='gray', alpha=0.3, s=15, label='Measured Data (Noisy)')
    ax1.plot(time_steps, curve_real, 'g-', linewidth=2, label='Target Physics')
    ax1.plot(time_steps, curve_ai, 'r--', linewidth=2, label='AI Extraction')
    ax1.set_ylabel("Vth Shift (V)", fontsize=12)
    ax1.set_title("GaN HEMT Trapping Analysis: Deep Learning vs. Physics", fontsize=14)
    ax1.legend()
    ax1.grid(True, linestyle=':', alpha=0.6)

   
    ax2.scatter(time_steps, residuals, color='blue', alpha=0.5, s=10)
    ax2.axhline(y=0, color='black', linestyle='-') 
    ax2.set_ylabel("Residual (V)", fontsize=10)
    ax2.set_xlabel("Stress Time (s)", fontsize=12)
    ax2.set_ylim(-0.1, 0.1) 
    ax2.grid(True, linestyle=':', alpha=0.6)
    
    
    plt.tight_layout()
    print(f"Plotting complete. Displaying Physics-AI Residual Analysis.")
    plt.savefig('results/gan_trapping_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def train_extractor():
    print("1. Loading GaN Degradation Dataset...")
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data_engine', 'gan_vth_data.csv')
    
    if not os.path.exists(data_path):
        print("Error: Run gan_physics.py first!")
        return

    df = pd.read_csv(data_path)
    
    X_list, y_list = [], []
    for device_id, group in df.groupby('Device_ID'):
        X_list.append(group['Measured_Vth'].values)
        y_list.append(group[['Target_V_max', 'Target_Tau', 'Target_Beta']].iloc[0].values)

    X = np.array(X_list)
    y = np.array(y_list)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("2. Training AI Multi-Layer Perceptron...")
    ai_model = MLPRegressor(hidden_layer_sizes=(100, 50, 25), max_iter=1000, random_state=42)
    ai_model.fit(X_train, y_train)

    print("3. Visualizing Performance...")
    predictions = ai_model.predict(X_test)
    time_steps = np.linspace(0, 1000, 100)
    
    
    visualize_gan_results(time_steps, X_test[0], y_test[0], predictions[0])

if __name__ == "__main__":
    train_extractor()