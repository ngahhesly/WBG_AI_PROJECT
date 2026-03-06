#%%
import os
import subprocess
import sys
import matplotlib
matplotlib.use('TkAgg') 
import matplotlib.pyplot as plt

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def main_menu():
    clear_screen()
    print("==================================================")
    print("    WBG-AI CHARACTERIZATION PROJECT ")
    print("    Developed for Semiconductor School Research Project")
    print("==================================================\n")
    print("[1] Generate GaN Trapping Data (Physics Engine)")
    print("[2] Generate SiC vs Si Switching Data (Physics Engine)")
    print("[3] Train GaN Parameter Extractor (AI Model)")
    print("[4] Train SiC Material Classifier (AI Model)")
    print("[5] Test PyTorch LSTM Architecture (AI Model)")
    print("[0] Exit\n")
    
    return input("Select an operation to run: ")

def run_script(script_path):
    print(f"\n--- Running {script_path} ---\n")
    subprocess.run([sys.executable, script_path])
    input("\nPress Enter to return to the main menu...")

if __name__ == "__main__":
    while True:
        choice = main_menu()
        if choice == '1': run_script("data_engine/gan_physics.py")
        elif choice == '2': run_script("data_engine/sic_physics.py")
        elif choice == '3': run_script("neural_networks/extractor_model.py")
        elif choice == '4': run_script("neural_networks/classifier_model.py")
        elif choice == '5': run_script("neural_networks/degradation_lstm.py")
        elif choice == '0': 
            print("Exiting WBG-AI PROJECT. Goodbye!")
            break