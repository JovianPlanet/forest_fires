import os
import numpy as np
import torch
from torch import nn, optim, save
from torch.utils.data import DataLoader
from dataset import VAEDataset
from vae import BasicVAE #,VAE
from vae_losses import kl_loss, vae_loss, basic_vae_loss
from config import vae_config
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def train_vae(X_train, label='vae'):
    bs = vae_config['batch_size']
    train_data = VAEDataset(X_train)
    train_dataloader = DataLoader(train_data, batch_size=bs, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #model = VAE().to(device)
    model = BasicVAE().to(device)
    optimizer = optim.Adam(model.parameters(), lr=vae_config['vae_lr'])
    scheduler = optim.lr_scheduler.StepLR(optimizer, 
                                            step_size=200, # StepLR
                                            gamma=0.5, # StepLR
                                            #start_factor=0.1, # LinearLR
                                            #end_factor=0.1, # LinearLR
                                            #total_iters=vae_config['vae_epochs'] # LinearLR
    )

    losses = []
    model.train()  # Flatten the data
    for epoch in range(vae_config['vae_epochs']):
        overall_loss = 0
        tc = 0
        for batch_idx, batch_data in enumerate(train_dataloader):
            batch_data = batch_data.detach().clone().float().to(device)#torch.tensor(batch_data, dtype=torch.float32)
            optimizer.zero_grad()

            pred, mu, log_var = model(batch_data)
            #pred = model(batch_data)
            #loss = kl_loss(batch_data, x_hat, mu, log_var)
            #loss = vae_loss(pred, batch_data)
            loss = basic_vae_loss(pred, batch_data, mu, log_var)
            
            overall_loss += loss.item()
            tc += 1
            
            loss.backward()
            optimizer.step()
        scheduler.step()
        epoch_loss = overall_loss / tc
        losses.append(epoch_loss)
        if (epoch + 1) % 50 == 0:
            print(f"Epoch [{epoch + 1}/{vae_config['vae_epochs']}], Loss: {epoch_loss:.4f}")
            print("\tEpoch", epoch + 1, "\tAverage Loss: ", overall_loss/(batch_idx*bs))
    save_dir = './forest_fires/reports/CVAE'
    os.makedirs(save_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(losses, 'r-', linewidth=1.5)
    ax.set_title(f"VAE — Función de pérdida (MSE + KL) [{label}]")
    ax.set_xlabel("Época")
    ax.set_ylabel("Pérdida")
    ax.grid(True, linestyle='--', alpha=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, f'vae_loss_{label}.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Curva de pérdida guardada: {save_dir}/vae_loss_{label}.png")

    # Generar muestras
    gen_X = []#np.empty((1, 8))
    model.eval()
    with torch.no_grad():
        for _ in range(vae_config["n_samples"]):
            #mean = np.random.rand()
            #var = np.random.rand()
            z_sample = torch.randn(1, 2).to(device)
            #z_sample = torch.tensor([[mean, var]], dtype=torch.float).to(device)
            x_decoded = model.decode(z_sample)
            sample = x_decoded.detach().cpu().numpy()

            gen_X.append(sample.squeeze())

    return np.array(gen_X)