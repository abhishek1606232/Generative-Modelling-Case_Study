import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
from torchvision.utils import make_grid, save_image
from torch.utils.data import DataLoader, Subset
from medmnist.dataset import BloodMNIST

def main():

    # 1. SETTINGS
    root = "./data"
    output_dir = "outputs_task2_part1"
    os.makedirs(root, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    batch_size = 32
    image_size = 32
    nz = 64
    ngf = 64
    ndf = 64
    num_epochs = 10
    lr = 0.0002
    beta1 = 0.5

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # 2. DATA
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    dataset = BloodMNIST(split="train", root=root, download=True, transform=transform)

    # Reduce dataset for speed
    dataset = Subset(dataset, list(range(2000)))

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0  
    )

    # 3. VISUALIZE REAL DATA
    def denormalize(img):
        return img * 0.5 + 0.5

    real_batch = next(iter(loader))[0]
    grid = make_grid(denormalize(real_batch[:16]), nrow=4)

    plt.figure(figsize=(6,6))
    plt.title("Real BloodMNIST Samples")
    plt.axis("off")
    plt.imshow(grid.permute(1,2,0))
    plt.savefig(f"{output_dir}/real_samples.png")
    plt.close()

    # 4. MODELS
    class Generator(nn.Module):
        def __init__(self):
            super().__init__()
            self.main = nn.Sequential(
                nn.ConvTranspose2d(nz, ngf*4, 4, 1, 0),
                nn.BatchNorm2d(ngf*4),
                nn.ReLU(),

                nn.ConvTranspose2d(ngf*4, ngf*2, 4, 2, 1),
                nn.BatchNorm2d(ngf*2),
                nn.ReLU(),

                nn.ConvTranspose2d(ngf*2, ngf, 4, 2, 1),
                nn.BatchNorm2d(ngf),
                nn.ReLU(),

                nn.ConvTranspose2d(ngf, 3, 4, 2, 1),
                nn.Tanh()
            )

        def forward(self, x):
            return self.main(x)

    class Discriminator(nn.Module):
        def __init__(self):
            super().__init__()
            self.main = nn.Sequential(
                nn.Conv2d(3, ndf, 4, 2, 1),
                nn.LeakyReLU(0.2),

                nn.Conv2d(ndf, ndf*2, 4, 2, 1),
                nn.BatchNorm2d(ndf*2),
                nn.LeakyReLU(0.2),

                nn.Conv2d(ndf*2, ndf*4, 4, 2, 1),
                nn.BatchNorm2d(ndf*4),
                nn.LeakyReLU(0.2),

                nn.Conv2d(ndf*4, 1, 4, 1, 0),
                nn.Sigmoid()
            )

        def forward(self, x):
            return self.main(x).view(-1)

    # 5. INIT
    def weights_init(m):
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    netG = Generator().to(device)
    netD = Discriminator().to(device)

    netG.apply(weights_init)
    netD.apply(weights_init)

    criterion = nn.BCELoss()

    optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(beta1, 0.999))
    optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(beta1, 0.999))

    fixed_noise = torch.randn(16, nz, 1, 1, device=device)

    # 6. TRAINING
    G_losses = []
    D_losses = []

    print("Training started...")

    for epoch in range(num_epochs):
        for i, (real, _) in enumerate(loader):

            real = real.to(device)
            b_size = real.size(0)

            real_labels = torch.ones(b_size, device=device)
            fake_labels = torch.zeros(b_size, device=device)

            # Train D
            netD.zero_grad()
            output_real = netD(real)
            loss_real = criterion(output_real, real_labels)

            noise = torch.randn(b_size, nz, 1, 1, device=device)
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

        # Save generated images
        with torch.no_grad():
            fake_fixed = netG(fixed_noise).cpu()

        save_image(
            denormalize(fake_fixed),
            f"{output_dir}/epoch_{epoch+1}.png",
            nrow=4
        )

    # 7. LOSS PLOT
    plt.figure()
    plt.plot(G_losses, label="Generator")
    plt.plot(D_losses, label="Discriminator")
    plt.legend()
    plt.title("Loss Curve")
    plt.savefig(f"{output_dir}/loss_curve.png")
    plt.close()

    # 8. REAL VS FAKE
    real = next(iter(loader))[0][:16]

    with torch.no_grad():
        fake = netG(torch.randn(16, nz, 1, 1, device=device)).cpu()

    plt.figure(figsize=(10,5))

    plt.subplot(1,2,1)
    plt.title("Real")
    plt.axis("off")
    plt.imshow(make_grid(denormalize(real), nrow=4).permute(1,2,0))

    plt.subplot(1,2,2)
    plt.title("Fake")
    plt.axis("off")
    plt.imshow(make_grid(denormalize(fake), nrow=4).permute(1,2,0))

    plt.savefig(f"{output_dir}/real_vs_fake.png")
    plt.close()

    print("DONE — Outputs saved in:", output_dir)


# RUN SAFE FOR WINDOWS
if __name__ == "__main__":
    main()