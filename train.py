import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from dataset import CustomFiresDataset
from nn import MLP
from torch import nn, optim, save
import torch
from config import config

def train(X_train, X_val, y_train, y_val):
    # Training
    best_vacc = - np.inf

    train_data = CustomFiresDataset(X_train, y_train)
    val_data = CustomFiresDataset(X_val, y_val)
    train_dataloader = DataLoader(train_data, batch_size=config['batch_size'], shuffle=True)
    val_dataloader = DataLoader(val_data, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    INPUT_DIM = X_train.shape[1] # X is 2-dimensional
    HIDDEN_DIM = config['hdims']
    NUM_CLASSES = config['nclasses']
    model = MLP(input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, num_classes=NUM_CLASSES).to(device)
    # Define loss function and optimizer
    criterion = nn.BCELoss()#nn.BCEWithLogitsLoss()#nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['lr'])
    scheduler = optim.lr_scheduler.StepLR(optimizer, 
                                            step_size=250, # StepLR
                                            gamma=0.1, # StepLR
                                            #start_factor=0.1, # LinearLR
                                            #end_factor=0.1, # LinearLR
                                            #total_iters=config['n_epochs'] # LinearLR
    )

    # Training loop
    num_epochs = config['n_epochs']
    losses = []
    for epoch in range(num_epochs):
        eacc = 0 # train accuracy del batch
        tc = 0 # batch counter
        running_loss = 0.0
        model.train()
        for batch_data, batch_labels in train_dataloader:
            # Convert numpy arrays to torch tensors
            batch_data = batch_data.detach().clone().float().to(device)#torch.tensor(batch_data, dtype=torch.float32)
            batch_labels = batch_labels.detach().clone().long().to(device)#torch.tensor(batch_labels, dtype=torch.long)
            #print(batch_labels)
    
            # Forward pass
            y_pred = model(batch_data)            
        
            # Loss
            #m = nn.Sigmoid()
            loss = criterion(y_pred, batch_labels.unsqueeze(1).float())
        
            # Zero all gradients
            optimizer.zero_grad()
        
            # Backward pass
            loss.backward()
            #print(loss.item())
        
            # Update weights
            optimizer.step()
            running_loss += loss.item()
            eacc += (torch.round(y_pred) == batch_labels.unsqueeze(1)).float().mean()
            tc += 1
            #
        eacc = eacc/tc

        vc = 0
        vacc = 0
        model.eval()
        with torch.no_grad():
            for vbatch_data, vbatch_labels in val_dataloader:
                # Convert numpy arrays to torch tensors
                vbatch_data = vbatch_data.detach().clone().to(device).float() #torch.tensor(vbatch_data, dtype=torch.float32).to(device)
                vbatch_labels = vbatch_labels.detach().clone().to(device).float() #torch.tensor(vbatch_labels, dtype=torch.long).to(device)
                vc += 1
                yv_pred = model(vbatch_data).to(device)#.max(dim=1)[1]
                vacc += (torch.round(yv_pred) == vbatch_labels.unsqueeze(1)).float().mean()

        vprom = vacc / vc
        epoch_loss = running_loss / tc
        losses.append(epoch_loss)
        if (epoch + 1) % 50 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}')
            print(f"LR = {optimizer.param_groups[0]["lr"]}")
            print(f"Train accuracy = {eacc}")
            print(f"Val vacc = {vprom}")
        if vprom > best_vacc:
            best_vacc = vprom
            print(f"Best Val accuracy obtained: {vprom}. Saving model weights! Epoch = {epoch+1}")
            save(model.state_dict(), './forest_fires/model.pth') #best_weights=copy.deepcopy(model.state_dict())
        scheduler.step()
    plt.plot(np.array(losses), 'r')
    plt.title("ANN Función de costo (Entropía cruzada binaria)")
    plt.ylabel("Costo")
    plt.xlabel("Época")
    #plt.show()
    
if __name__ == "__main__":
    train()
