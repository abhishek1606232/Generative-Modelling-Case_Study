import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

# Generator Model
class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(100, 128),    # Input noise of size 100
            nn.ReLU(),
            nn.Linear(128, 1),      # Output is 1-dimensional (sine wave)
        )
    
    def forward(self, x):
        return self.fc(x)

# Discriminator Model
class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(1, 128),      # Input is 1-dimensional (real or fake sine wave)
            nn.ReLU(),
            nn.Linear(128, 1),      # Output is a probability (real or fake)
            nn.Sigmoid()            # Sigmoid for binary classification
        )
    
    def forward(self, x):
        return self.fc(x)

# Initialize models
generator = Generator()
discriminator = Discriminator()

# Loss and Optimizer
criterion = nn.BCELoss()  # Binary Cross-Entropy loss
lr = 0.0002
optimizer_g = optim.Adam(generator.parameters(), lr=lr)
optimizer_d = optim.Adam(discriminator.parameters(), lr=lr)

# Generate real sine wave data
def generate_real_data():
    x = np.linspace(-np.pi, np.pi, 1000)  # 1000 points in range from -π to π
    y = np.sin(x)                          # Generate sine values
    return torch.tensor(y).float().view(-1, 1)  # Convert to tensor and reshape

# Training the GAN
def train_gan(num_epochs=5000):
    for epoch in range(num_epochs):
        # Train Discriminator: Maximize log(D(x)) + log(1 - D(G(z)))
        real_data = generate_real_data()
        noise = torch.randn(real_data.size(0), 100)  # Generate random noise for the generator
        fake_data = generator(noise)  # Generate fake sine wave from the generator

        # Train on real data
        optimizer_d.zero_grad()
        real_labels = torch.ones(real_data.size(0), 1)  # Label for real data
        output_real = discriminator(real_data)
        d_loss_real = criterion(output_real, real_labels)

        # Train on fake data
        fake_labels = torch.zeros(fake_data.size(0), 1)  # Label for fake data
        output_fake = discriminator(fake_data.detach())  # Detach to avoid backprop through generator
        d_loss_fake = criterion(output_fake, fake_labels)

        # Backprop and optimize Discriminator
        d_loss = d_loss_real + d_loss_fake
        d_loss.backward()
        optimizer_d.step()

        # Train Generator: Maximize log(D(G(z)))
        optimizer_g.zero_grad()
        output_fake = discriminator(fake_data)  # Want to fool the discriminator
        g_loss = criterion(output_fake, real_labels)  # Generator wants fake data to be classified as real
        g_loss.backward()
        optimizer_g.step()

        # Print progress and visualize results every 500 epochs
        if epoch % 500 == 0:
            print(f'Epoch [{epoch}/{num_epochs}], D Loss: {d_loss.item()}, G Loss: {g_loss.item()}')

            # Generate and plot samples for visualization
            with torch.no_grad():
                fake_samples = generator(torch.randn(100, 100))  # Generate fake sine-wave samples
                plt.plot(fake_samples.numpy())  # Plot the generated samples
                plt.title("Generated Sine-Wave")
                plt.show()

# Start training the GAN
train_gan()