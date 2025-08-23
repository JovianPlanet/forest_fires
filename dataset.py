from torch.utils.data import Dataset

class CustomFiresDataset(Dataset):
    def __init__(self, X, y, transform=None, target_transform=None):
        self.labels = y
        self.X = X
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        sample = self.X[idx]
        label = self.labels[idx]
        if self.transform:
            sample = self.transform(sample)
        if self.target_transform:
            label = self.target_transform(label)
        return sample, label
    
class VAEDataset(Dataset):
    def __init__(self, X, transform=None, target_transform=None):
        self.X = X
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx]
    
if __name__ == "__main__":
    from torch.utils.data import DataLoader
    from eda import eda
    X_train, X_val, X_test, y_train, y_val, y_test = eda()
    train_data = CustomFiresDataset(X_train, y_train)
    val_data = CustomFiresDataset(X_val, y_val)
    train_dataloader = DataLoader(train_data, batch_size=64, shuffle=True)
    test_dataloader = DataLoader(val_data, batch_size=64, shuffle=True)

    train_features, train_labels = next(iter(train_dataloader))
    print(f"Feature batch shape: {train_features.size()}")
    print(f"Labels batch shape: {train_labels.size()}")
    dato = train_features[0].squeeze()
    y = train_labels[0]

    print(f"Dato: {dato}, Label: {y}")
     