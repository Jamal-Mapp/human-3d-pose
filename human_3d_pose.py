# -----------------------------
# Imports
# -----------------------------
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# -----------------------------
# Device setup
# -----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Synthetic Dataset
# -----------------------------
class SyntheticHumanDataset(Dataset):
    def __init__(self, n=200):
        self.images = torch.rand(n, 3, 224, 224)  # random RGB images
        self.joints_3d = torch.randn(n, 24, 3) * 0.1  # synthetic 3D joints

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.images[i], self.joints_3d[i]

# -----------------------------
# Instantiate dataset and loader
# -----------------------------
train_ds = SyntheticHumanDataset(500)
train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)

# Lightweight Model
class TinyRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 72)  # 24 joints × 3 coords
        )

    def forward(self, x):
        feat = self.encoder(x)
        out = self.head(feat)
        return out.view(-1, 24, 3)

# Instantiate model, optimizer, and loss
model = TinyRegressor()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

# Training Loop
epochs = 10
print("Starting training...")
for epoch in range(epochs):
    total_loss = 0.0
    for imgs, joints_gt in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
        preds = model(imgs)
        loss = criterion(preds, joints_gt)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{epochs} | Avg Loss: {avg_loss:.4f}")

print("Training complete.")

# Evaluation
model.eval()
img, gt = train_ds[0]
with torch.no_grad():
    pred = model(img.unsqueeze(0)).squeeze(0).numpy()

print("Predicted joints shape:", pred.shape)

# -----------------------------
# Visualization with Matplotlib
# -----------------------------
print("Rendering stable 3D mesh + joint visualization...")

from mpl_toolkits.mplot3d import Axes3D

# Joints
joints = pred  # (24,3)

# Create a simple mesh connecting consecutive joints
mesh_vertices = joints
mesh_faces = np.array([[i, i+1, (i+2)%len(joints)] for i in range(len(joints)-2)])

# 3D Figure
fig = plt.figure(figsize=(8,8))
ax = fig.add_subplot(111, projection='3d')

# Plot mesh edges
for f in mesh_faces:
    tri = mesh_vertices[f]
    ax.plot(tri[:,0], tri[:,1], tri[:,2], color='b', alpha=0.5)

# Plot joints as red points
ax.scatter(joints[:,0], joints[:,1], joints[:,2], c='r', s=50)

# Set axes limits
max_range = np.ptp(joints, axis=0).max() * 0.6
mid = joints.mean(axis=0)
ax.set_xlim(mid[0]-max_range, mid[0]+max_range)
ax.set_ylim(mid[1]-max_range, mid[1]+max_range)
ax.set_zlim(mid[2]-max_range, mid[2]+max_range)

ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
ax.view_init(elev=20, azim=30)
plt.title("Predicted 3D Joints + Mesh")
plt.show()

# -----------------------------
# Save Checkpoint
# -----------------------------
torch.save(model.state_dict(), "tiny_regressor_demo.pth")
print("Model checkpoint saved as tiny_regressor_demo.pth")