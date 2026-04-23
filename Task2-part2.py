import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA

# 1. Settings 
data_path = "Wednesday-workingHours.pcap_ISCX.csv"  # make sure file is here
batch_size = 64
nz = 32
num_epochs = 20
lr = 0.0002

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# 2. Data 
df = pd.read_csv(data_path)

df.columns = df.columns.str.strip()

print("Columns:", df.columns.tolist())

# Clean dataset
df = df.replace([np.inf, -np.inf], np.nan).dropna()

# Label exists
if "Label" not in df.columns:
    raise Exception("'Label' column not found. Check dataset file.")

df = df[df["Label"].isin([
    "BENIGN",
    "DoS Hulk",
    "DoS GoldenEye",
    "DoS slowloris",
    "DoS Slowhttptest"
])]

# Numeric features
df = df.select_dtypes(include=[np.number])

# Reduce dataset 
df = df.sample(n=min(5000, len(df)), random_state=42)

# Normalize
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(df)

data_tensor = torch.tensor(data_scaled, dtype=torch.float32)

dataset = TensorDataset(data_tensor)
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

data_dim = data_tensor.shape[1]
print("Feature size:", data_dim)

# 3. MLP gan
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(nz, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, data_dim),
            nn.Tanh()
        )

    def forward(self, x):
        return self.model(x)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(data_dim, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)

netG = Generator().to(device)
netD = Discriminator().to(device)

criterion = nn.BCELoss()

optimizerG = optim.Adam(netG.parameters(), lr=lr)
optimizerD = optim.Adam(netD.parameters(), lr=lr)

# 4. Training
G_losses = []
D_losses = []

print("Training started...")

for epoch in range(num_epochs):
    for (real_batch,) in loader:

        real = real_batch.to(device)
        b_size = real.size(0)

        real_labels = torch.ones(b_size, 1).to(device)
        fake_labels = torch.zeros(b_size, 1).to(device)

        # Train Discriminator
        netD.zero_grad()

        output_real = netD(real)
        loss_real = criterion(output_real, real_labels)

        noise = torch.randn(b_size, nz).to(device)
        fake = netG(noise)

        output_fake = netD(fake.detach())
        loss_fake = criterion(output_fake, fake_labels)

        loss_D = loss_real + loss_fake
        loss_D.backward()
        optimizerD.step()

        # Train Generator
        netG.zero_grad()

        output = netD(fake)
        loss_G = criterion(output, real_labels)
        loss_G.backward()
        optimizerG.step()

        G_losses.append(loss_G.item())
        D_losses.append(loss_D.item())

    print(f"Epoch {epoch+1}/{num_epochs} | Loss D: {loss_D:.3f} | Loss G: {loss_G:.3f}")

# 5. GENERATE SYNTHETIC DATA
with torch.no_grad():
    fake_data = netG(torch.randn(1000, nz).to(device)).cpu().numpy()

real_data = data_scaled[:1000]

# 6. PCA 
pca = PCA(n_components=2)

real_pca = pca.fit_transform(real_data)
fake_pca = pca.transform(fake_data)

plt.figure(figsize=(6,6))
plt.scatter(real_pca[:,0], real_pca[:,1], alpha=0.5, label="Real")
plt.scatter(fake_pca[:,0], fake_pca[:,1], alpha=0.5, label="Fake")
plt.legend()
plt.title("Real vs Fake Network Traffic (PCA)")
plt.savefig("pca_comparison.png")
plt.show()

# 7. LOSS CURVE
plt.figure()
plt.plot(G_losses, label="Generator")
plt.plot(D_losses, label="Discriminator")
plt.legend()
plt.title("Loss Curve")
plt.savefig("loss_curve_part2.png")
plt.show()

print("Completed")