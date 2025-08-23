import torch
from nn import MLP
from torch.utils.data import DataLoader
from dataset import CustomFiresDataset
from config import config

def predict(X_test, y_test):

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nUsing {device} device\n")

    test_data = CustomFiresDataset(X_test, y_test)
    test_dataloader = DataLoader(test_data)

    INPUT_DIM = X_test.shape[1] # X is 2-dimensional
    HIDDEN_DIM = config['hdims']
    NUM_CLASSES = config['nclasses']

    model = MLP(input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, num_classes=NUM_CLASSES)
    model.load_state_dict(torch.load("./forest_fires/model.pth"))

    """print(f'Test del modelo {config["weights"]}\n')

    acc = BinaryAccuracy().to(device, dtype=torch.double)    # Accuracy
    pre = BinaryPrecision().to(device, dtype=torch.double)   # Precision
    spe = BinarySpecificity().to(device, dtype=torch.double) # Specificity
    f1s = BinaryF1Score().to(device, dtype=torch.double)     # F1 Score
    rec = BinaryRecall().to(device, dtype=torch.double)      # Recall (Sensibilidad) 

    metrics = []

    # Freeze gradients"""
    trues = 0
    with torch.no_grad():
        model.eval() # Congelar las capas
        for i, data in enumerate(test_dataloader):
            X, y = data
            X = X.detach().clone().float()#torch.tensor(X, dtype=torch.float32)
            y = y.detach().clone().long()#torch.tensor(y, dtype=torch.long)

            # calculate outputs by running X through the network
            outputs = model(X)

            if torch.round(outputs) == y.unsqueeze(1):
                trues += 1
        print(f"Test accuracy = {trues/(i+1)}")


        '''Metricas''' 
        """metrics.append([i, 
                        acc.forward(outputs, y.unsqueeze(1)).item(),
                        pre.forward(outputs, y.unsqueeze(1)).item(),
                        spe.forward(outputs, y.unsqueeze(1)).item(),
                        f1s.forward(outputs, y.unsqueeze(1)).item(),
                        rec.forward(outputs, y.unsqueeze(1)).item()]
        )
        '''Fin metricas'''
        
        if (i + 1) % 10 == 0:
            print(f'\nMetricas promedio hasta el batch No. {i+1}:')
            print(f'Accuracy      = {acc.compute():.3f}')
            print(f'Precision     = {pre.compute():.3f}')
            print(f'Especificidad = {spe.compute():.3f}')
            print(f'F1 Score      = {f1s.compute():.3f}')
            print(f'Sensibilidad  = {rec.compute():.3f}\n')"""

        #plot_batch_full(X.squeeze(1), y, preds.squeeze(1))
        #if torch.any(y):
        #plot_overlays(X.squeeze(1), y, preds.squeeze(1))
        
"""print(f'\nMetricas totales:')
print(f'Accuracy      = {acc.compute():.3f}')
print(f'Precision     = {pre.compute():.3f}')
print(f'Especificidad = {spe.compute():.3f}')
print(f'F1 Score      = {f1s.compute():.3f}')
print(f'Sensibilidad  = {rec.compute():.3f}\n')
df_metrics = pd.DataFrame(metrics, columns=['Batch', 'Accuracy', 'Precision', 'Specificity', 'F1Score', 'Recall'])
df_metrics = df_metrics.assign(id=df_metrics.index.values)
df_metrics.to_csv(config['test_fn'])"""