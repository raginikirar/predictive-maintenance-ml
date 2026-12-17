import sys
sys.path.append('src')

from predictive_maintenance import PredictiveMaintenance

if __name__ == "__main__":
    pm = PredictiveMaintenance('data/ai4i2020.csv')
    results, models = pm.run_pipeline()