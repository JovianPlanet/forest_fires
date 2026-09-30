"""Métodos de aumento de datos comparados bajo el mismo protocolo.

Todos los generadores:
  - se ajustan SOLO con la submuestra real de entrenamiento (sin fuga);
  - trabajan en el espacio escalado a [0, 1] con un MinMaxScaler ajustado a esa submuestra;
  - devuelven `k` muestras sintéticas POR CLASE, ya desescaladas, recortadas al rango
    observado en la submuestra y con las variables enteras redondeadas (mismo
    posprocesamiento del artículo, aplicado igual a todos los métodos).

Para no re-entrenar el generador por cada tamaño de aumento, `generar(k_max)` produce el
banco máximo y el experimento toma prefijos (k <= k_max), como en el código original.
"""
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import MinMaxScaler

METODOS = ['ROS', 'Ruido', 'SMOTE', 'CTGAN', 'TVAE', 'CVAE']


class _Base:
    def __init__(self, seed=0, device='cpu', epochs=None):
        self.seed, self.device, self.epochs = seed, device, epochs

    def ajustar(self, X, y):
        self.X_raw, self.y = np.asarray(X, float), np.asarray(y, int)
        self.scaler = MinMaxScaler().fit(self.X_raw)
        self.Xs = self.scaler.transform(self.X_raw)
        self.min_, self.max_ = self.X_raw.min(0), self.X_raw.max(0)
        self.enteras = np.all(np.isclose(self.X_raw, np.round(self.X_raw)), axis=0)
        self._ajustar()
        return self

    def generar(self, k):
        """k muestras por clase -> (X_sint [2k, d], y_sint [2k])."""
        rng = np.random.default_rng(self.seed + 7)
        Xs, ys = [], []
        for c in (0, 1):
            Z = np.clip(self._muestrear(c, k, rng), 0, 1)
            Xs.append(Z); ys.append(np.full(k, c))
        # intercalar clases para que los prefijos queden balanceados
        X = np.empty((2 * k, self.Xs.shape[1])); y = np.empty(2 * k, int)
        X[0::2], X[1::2], y[0::2], y[1::2] = Xs[0], Xs[1], ys[0], ys[1]
        X = self.scaler.inverse_transform(X)
        X = np.clip(X, self.min_, self.max_)
        X[:, self.enteras] = np.round(X[:, self.enteras])
        return X, y

    def _ajustar(self):
        pass


class ROS(_Base):
    """Sobremuestreo aleatorio: réplicas exactas de registros reales (control)."""
    def _muestrear(self, c, k, rng):
        Xc = self.Xs[self.y == c]
        return Xc[rng.integers(0, len(Xc), k)]


class Ruido(_Base):
    """Réplicas con ruido gaussiano (sigma = 0,05 en escala [0,1]) (control)."""
    sigma = 0.05

    def _muestrear(self, c, k, rng):
        Xc = self.Xs[self.y == c]
        return Xc[rng.integers(0, len(Xc), k)] + rng.normal(0, self.sigma, (k, Xc.shape[1]))


class SMOTE(_Base):
    """Interpolación entre un registro y uno de sus k vecinos de la misma clase."""
    def _muestrear(self, c, k, rng):
        from sklearn.neighbors import NearestNeighbors
        Xc = self.Xs[self.y == c]
        kn = min(5, len(Xc) - 1)
        if kn < 1:
            return Xc[rng.integers(0, len(Xc), k)]
        nn_ = NearestNeighbors(n_neighbors=kn + 1).fit(Xc)
        vecinos = nn_.kneighbors(Xc, return_distance=False)[:, 1:]
        i = rng.integers(0, len(Xc), k)
        j = vecinos[i, rng.integers(0, kn, k)]
        lam = rng.random((k, 1))
        return Xc[i] + lam * (Xc[j] - Xc[i])


class _CTGANBase(_Base):
    """CTGAN / TVAE (paquete `ctgan` de SDV). Se ajusta un generador por clase,
    porque TVAE no admite muestreo condicional y así ambos se comparan igual."""
    clase_modelo = None

    def _ajustar(self):
        import ctgan
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        self.modelos = {}
        cols = [f'x{i}' for i in range(self.Xs.shape[1])]
        for c in (0, 1):
            dfc = pd.DataFrame(self.Xs[self.y == c], columns=cols)
            n = len(dfc)
            bs = max(2, min(500, 2 * (n // 2)))       # par y <= n
            kw = dict(epochs=self.epochs or 300, batch_size=bs, verbose=False)
            import inspect
            params = inspect.signature(ctgan.TVAE.__init__).parameters
            kw['enable_gpu' if 'enable_gpu' in params else 'cuda'] = (self.device != 'cpu')
            if self.clase_modelo == 'CTGAN':
                m = ctgan.CTGAN(pac=1, **kw)
            else:
                m = ctgan.TVAE(**kw)
            m.fit(dfc)
            self.modelos[c] = m

    def _muestrear(self, c, k, rng):
        torch.manual_seed(self.seed + c)
        return self.modelos[c].sample(k).values.astype(float)


class CTGAN(_CTGANBase):
    clase_modelo = 'CTGAN'


class TVAE(_CTGANBase):
    clase_modelo = 'TVAE'


class _RedCVAE(nn.Module):
    """Arquitectura del artículo: encoder 9->64->32, latente 4, decoder simétrico, salida Sigmoid."""
    def __init__(self, x_dim, latent=4, h=(64, 32)):
        super().__init__()
        self.latent = latent
        self.enc = nn.Sequential(nn.Linear(x_dim + 1, h[0]), nn.ReLU(), nn.Linear(h[0], h[1]), nn.ReLU())
        self.mu, self.logvar = nn.Linear(h[1], latent), nn.Linear(h[1], latent)
        self.dec = nn.Sequential(nn.Linear(latent + 1, h[1]), nn.ReLU(), nn.Linear(h[1], h[0]), nn.ReLU(),
                                 nn.Linear(h[0], x_dim), nn.Sigmoid())

    def forward(self, x, c):
        h = self.enc(torch.cat([x, c], 1))
        mu, lv = self.mu(h), self.logvar(h)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        return self.dec(torch.cat([z, c], 1)), mu, lv


class CVAE(_Base):
    """CVAE del artículo (beta = 1, Adam 1e-3, lote 32). Sin conjunto de validación interno:
    con pocas muestras se entrena un número fijo de épocas para no usar datos externos."""
    def _ajustar(self):
        torch.manual_seed(self.seed)
        dev = torch.device(self.device)
        X = torch.tensor(self.Xs, dtype=torch.float32, device=dev)
        C = torch.tensor(self.y, dtype=torch.float32, device=dev).unsqueeze(1)
        self.red = _RedCVAE(X.shape[1]).to(dev)
        opt = torch.optim.Adam(self.red.parameters(), lr=1e-3)
        n, bs = len(X), 32
        g = torch.Generator(device='cpu').manual_seed(self.seed)
        for _ in range(self.epochs or 200):
            perm = torch.randperm(n, generator=g)
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                xr, mu, lv = self.red(X[idx], C[idx])
                rec = ((xr - X[idx]) ** 2).sum()
                kld = -0.5 * torch.sum(1 + lv - mu.pow(2) - lv.exp())
                loss = (rec + kld) / len(idx)
                opt.zero_grad(); loss.backward(); opt.step()
        self.red.eval()

    def _muestrear(self, c, k, rng):
        dev = next(self.red.parameters()).device
        torch.manual_seed(self.seed + 100 + c)
        with torch.no_grad():
            z = torch.randn(k, self.red.latent, device=dev)
            cc = torch.full((k, 1), float(c), device=dev)
            return self.red.dec(torch.cat([z, cc], 1)).cpu().numpy()


def crear(nombre, seed=0, device='cpu', epochs=None):
    return {'ROS': ROS, 'Ruido': Ruido, 'SMOTE': SMOTE, 'CTGAN': CTGAN,
            'TVAE': TVAE, 'CVAE': CVAE}[nombre](seed=seed, device=device, epochs=epochs)
