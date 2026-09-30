# CNN Configuration dict
config = {"lr": 0.0001,
          "batch_size": 256,
          "n_epochs": 500,
          'hdims': 32,
          'nclasses': 1
}

# VAE configuration dict
vae_config = {"vae_lr": 0.0001,
              "batch_size": 128,
              "in_dims": 8,
              "hidden_dims": 32,
              "latent_dims": 16,
              "embed_dims": 2,
              "vae_epochs": 500,
              "n_samples": 7888
}

