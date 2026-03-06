import numpy as np
import pandas as pd
import os

def generate_switching_data(num_samples=1000, filename="sic_waveforms.csv"):
    print("Initializing SiC vs Si Switching Physics Engine...")
    np.random.seed(42)
    
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(current_dir, filename)
    
    time_steps = np.linspace(0, 100, 50) 
    data = []

    for i in range(num_samples):
        material = np.random.choice([0, 1]) 
        
        if material == 0: 
            tau = np.random.uniform(15.0, 25.0) 
        else:             
            tau = np.random.uniform(2.0, 8.0)   
            
        v_applied = 400 
        waveform = v_applied * np.exp(-time_steps / tau)
        noise = np.random.normal(0, 5, len(time_steps))
        waveform_noisy = waveform + noise
        
        row = {'Sample_ID': i, 'Material_Label': material}
        for t_idx, v_val in enumerate(waveform_noisy):
            row[f'V_ns_{int(time_steps[t_idx])}'] = v_val
        data.append(row)

    df = pd.DataFrame(data)
    df.to_csv(save_path, index=False)
    print(f"Success! Generated {num_samples} switching waveforms.")
    print(f"Dataset securely saved to: {save_path}")

if __name__ == "__main__":
    generate_switching_data()