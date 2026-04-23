import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from torchvision.utils import make_grid, save_image

# 1. SETTINGS
data_path = "pizza.npy"
batch_size = 64
image_size = 28
nz = 64
num_epochs = 10
lr = 0.0002

output_dir = "outputs_task2_part3"
os.makedirs(output_dir, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# 2. LOAD DATA
data = np.load(data_path)

# Normalize to [-1, 1]
data = data / 255.0
data = (data - 0.5) / 0.5

# Reshape to images
data = data.reshape(-1, 1, 28, 28)

# Reduce size for speed
data = data[:5000]

tensor_data = torch.tensor(data, dtype=torch.float32)

dataset = TensorDataset(tensor_data)
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# 3. MODELS
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(nz, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 28*28),
            nn.Tanh()
        )

    def forward(self, x):
        return self.model(x).view(-1, 1, 28, 28)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28*28, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)

netG = Generator().to(device)
netD = Discriminator().to(device)

criterion = nn.BCELoss()

optimizerG = optim.Adam(netG.parameters(), lr=lr)
optimizerD = optim.Adam(netD.parameters(), lr=lr)

fixed_noise = torch.randn(16, nz, device=device)

# 4. TRAINING
G_losses, D_losses = [], []

print("Training started...")

for epoch in range(num_epochs):
    for (real_batch,) in loader:

        real = real_batch.to(device)
        b_size = real.size(0)

        real_labels = torch.ones(b_size, 1).to(device)
        fake_labels = torch.zeros(b_size, 1).to(device)

        # Train D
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

        # Train G
        netG.zero_grad()

        output = netD(fake)
        loss_G = criterion(output, real_labels)
        loss_G.backward()
        optimizerG.step()

        G_losses.append(loss_G.item())
        D_losses.append(loss_D.item())

    print(f"Epoch {epoch+1}/{num_epochs} | Loss D: {loss_D:.3f} | Loss G: {loss_G:.3f}")

    # Save generated samples
    with torch.no_grad():
        fake_fixed = netG(fixed_noise).cpu()

    save_image(
        (fake_fixed + 1) / 2,
        f"{output_dir}/epoch_{epoch+1}.png",
        nrow=4
    )

# 5. LOSS CURVE
plt.figure()
plt.plot(G_losses, label="Generator")
plt.plot(D_losses, label="Discriminator")
plt.legend()
plt.title("Loss Curve - Pizza GAN")
plt.savefig(f"{output_dir}/loss_curve.png")
plt.show()

print("Completed")