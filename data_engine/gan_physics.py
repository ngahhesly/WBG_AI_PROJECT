import numpy as np
import pandas as pd
import os

def generate_gan_trapping_data(num_devices=500, filename="gan_vth_data.csv"):
    print("Initializing GaN HEMT Trapping Physics Engine...")
    np.random.seed(42)
    
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(current_dir, filename)
    
    time_steps = np.linspace(0, 1000, 100)
    data = []

    for device_id in range(num_devices):
        v_max = np.random.uniform(0.5, 1.5)      
        tau = np.random.uniform(10, 100)         
        beta = np.random.uniform(0.3, 0.7)       
        base_vth = np.random.uniform(1.2, 1.8)   

        vth_shift = base_vth + v_max * (1 - np.exp(-(time_steps / tau)**beta))
        noise = np.random.normal(0, 0.02, len(time_steps))
        vth_noisy = vth_shift + noise

        for t, v_th in zip(time_steps, vth_noisy):
            data.append({
                "Device_ID": device_id,
                "Time_s": t,
                "Target_V_max": v_max,
                "Target_Tau": tau,
                "Target_Beta": beta,
                "Measured_Vth": v_th
            })

    df = pd.DataFrame(data)
    df.to_csv(save_path, index=False)
    print(f"Success! Generated degradation data for {num_devices} GaN devices.")
    print(f"Dataset securely saved to: {save_path}")

if __name__ == "__main__":
    generate_gan_trapping_data()