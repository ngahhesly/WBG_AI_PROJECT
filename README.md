# AI-Driven Characterization of Wide Bandgap (WBG) Semiconductors

This repository contains a framework utilizing Deep Learning (MLP & LSTM networks) and a custom physics engine to simulate and analyze the behavior of Wide Bandgap devices (GaN HEMTs and SiC). The models are designed to extract underlying physics parameters from noisy degradation data and classify materials based on switching transients.

---

## Key Results

### 1. GaN Degradation Simulation & Parameter Extraction
The physics engine generates realistic threshold voltage ($V_{th}$) degradation curves for simulated GaN devices. A trained Neural Network maps this noisy time-series data back to the core physical degradation parameters.

![AI Prediction Accuracy](./results/GaN_AI_Analysis.png)
*> **Figure 1:** (Left) Simulated lab data showing $V_{th}$ shifts over time under stress. (Right) The model's prediction of the maximum voltage shift ($V_{max}$) compared to the true simulated parameters.*

### 2. GaN HEMT Trapping Analysis: Physics vs. Model
To verify the extraction capabilities, the model's output is plotted directly against the theoretical physics equations.

![GaN Trapping Analysis](./results/gan_trapping_analysis.png)
*> **Figure 2:** Parameter extraction showing strong agreement with the target physics curve of GaN degradation. The residual plot (bottom) demonstrates minimal deviation despite injected noise.*

### 3. Switching Transient Classification (Si vs. SiC)
A classifier was trained to differentiate between Silicon (Si) and Silicon Carbide (SiC) based on switching waveform decay rates.

![SiC vs Si Switching](./results/sic_switching_transient.png)
*> **Figure 3:** Comparison of switching transients. The model utilizes the $dV/dt$ decay to successfully classify the SiC waveforms.*

---

## Methodology and Code Structure

The project is structured into modular engines for data generation and machine learning:

### 1. Data Physics Engine
* **GaN Simulation:** Uses a stretched exponential function $V_{th}(t) = V_{base} + V_{max} \cdot (1 - e^{-(t/\tau)^\beta})$ to model charge trapping effects, applying randomized noise to simulate oscilloscope readings.
* **Si vs. SiC Simulation:** Generates switching waveforms utilizing material-specific time constants ($\tau$) to simulate the difference in decay rates between standard Si and WBG SiC.

### 2. Neural Network Architectures
* **Pipeline (`run_everything.py`):** An MLP Regressor `(100, 50)` that maps the synthesized device data to the corresponding physics parameters.
* **Parameter Extractor:** An expanded MLP Regressor `(100, 50, 25)` for deep mapping of noisy time-series data to $V_{max}$, $\tau$, and $\beta$.
* **Material Classifier:** An MLP Classifier `(64, 32)` designed to predict material types from transient voltage arrays.
* **Degradation Predictor:** A PyTorch LSTM network designed to predict future voltage shifts based on sequence history.

---

## Quick Start Guide

To run this project and reproduce the analytical graphs locally:

**1. Install Dependencies**
```bash
pip install -r requirements.txt


# To generate the primary GaN data and Accuracy Scatter Plot (Figure 1):
python plot.py

# To run the full interactive project (Generates Figures 1, 2 & 3):
python main.py