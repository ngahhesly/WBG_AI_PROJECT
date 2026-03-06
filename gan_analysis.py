import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor

def run_everything():
    print("1. Generating GaN Semiconductor Data...")
    np.random.seed(42)
    time_steps = np.linspace(0, 1000, 100)
    X_list, y_list = [], []

    for _ in range(500):
        v_max = np.random.uniform(0.5, 1.5)      
        tau = np.random.uniform(10, 100)         
        beta = np.random.uniform(0.3, 0.7)       
        base_vth = np.random.uniform(1.2, 1.8)   

        vth_shift = base_vth + v_max * (1 - np.exp(-(time_steps / tau)**beta))
        vth_noisy = vth_shift + np.random.normal(0, 0.02, len(time_steps))

        X_list.append(vth_noisy)
        y_list.append([v_max, tau, beta])

    X = np.array(X_list)
    y = np.array(y_list)

    print("2. Training the Neural Network (Please wait a few seconds)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    ai_model = MLPRegressor(hidden_layer_sizes=(100, 50), activation='relu', max_iter=500, random_state=42)
    ai_model.fit(X_train, y_train)
    
    predictions = ai_model.predict(X_test)
    print("3. AI Training Complete! Drawing the graphs now...")

    
    plt.style.use('dark_background') 
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    
    ax1.plot(time_steps, X_list[0], label="Noisy Lab Data", color='cyan', alpha=0.7)
    ax1.plot(time_steps, X_list[1], color='cyan', alpha=0.3)
    ax1.plot(time_steps, X_list[2], color='cyan', alpha=0.3)
    ax1.set_title("Simulated GaN Vth Degradation")
    ax1.set_xlabel("Stress Time (Seconds)")
    ax1.set_ylabel("Threshold Voltage (V)")
    ax1.legend()
    ax1.grid(color='gray', linestyle='--', linewidth=0.5)

    
    ax2.scatter(y_test[:, 0], predictions[:, 0], color='magenta', alpha=0.8)
    ax2.plot([0.5, 1.5], [0.5, 1.5], color='white', linestyle='--', linewidth=2) 
    ax2.set_title("AI Prediction Accuracy (Max Voltage Shift)")
    ax2.set_xlabel("True Physics Parameter (V)")
    ax2.set_ylabel("AI Predicted Parameter (V)")
    ax2.grid(color='gray', linestyle='--', linewidth=0.5)

    plt.tight_layout()
    plt.savefig('results/GaN_AI_Analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    run_everything()