import pandas as pd
from models.setmana3.experiments_model import ModellingExperiment

shots = pd.read_csv("data/processed/shots.csv")
summary = ModellingExperiment(shots).run()
print(summary)
print("Resultats a outputs/")
