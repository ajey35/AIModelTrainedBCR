import sys, json, joblib
import torch
import numpy as np
import os

# Load artifacts
artifacts_dir = os.path.join(os.path.dirname(__file__), "../artifacts")
scaler = joblib.load(os.path.join(artifacts_dir, "scaler.pkl"))
features = joblib.load(os.path.join(artifacts_dir, "feature_cols.pkl"))
model_path = os.path.join(artifacts_dir, "carbon_model.pth")

# Define the model class
import torch.nn as nn
class CarbonModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32,1)
        )
    def forward(self, x):
        return self.net(x)

model = CarbonModel(len(features))
model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
model.eval()

# Get input from command-line
input_json = json.loads(sys.argv[1])
X = np.array([[input_json[f] for f in features]], dtype=np.float32)
X = scaler.transform(X)
X_tensor = torch.tensor(X, dtype=torch.float32)

with torch.no_grad():
    pred = model(X_tensor).item()

print(pred)
