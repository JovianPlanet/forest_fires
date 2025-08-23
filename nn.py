from torch import nn
""" import torch.nn.functional as F

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim*4)
        self.fc3 = nn.Linear(hidden_dim*4, hidden_dim*8)
        self.fc4 = nn.Linear(hidden_dim*8, hidden_dim*4)
        self.fc5 = nn.Linear(hidden_dim*4, hidden_dim)
        self.fc6 = nn.Linear(hidden_dim, hidden_dim)
        self.fc7 = nn.Linear(hidden_dim, num_classes)
        self.batchnorm = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(0.2)
        self.sigmoid = nn.Sigmoid()

    def init_weights(self):
        nn.init.xavier_normal(self.fc1.weight, gain=nn.init.calculate_gain("relu"))

    def forward(self, x_in):
        z = F.relu(self.fc1(x_in)) # ReLU activation function added!
        #z = self.batchnorm(z)
        z = F.relu(self.fc2(z))
        #z = self.batchnorm(z)
        #z = self.dropout(z)
        z = F.relu(self.fc3(z))
        #z = self.dropout(z)
        z = F.relu(self.fc4(z))
        #z = self.dropout(z)
        z = F.relu(self.fc5(z))
        #z = F.relu(self.fc6(z))
        z = self.fc7(z)
        z = self.sigmoid(z)
        return z """


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.bn2 = nn.BatchNorm1d(hidden_dim * 2)
        self.fc3 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.bn3 = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(0.3)
        self.fc_out = nn.Linear(hidden_dim, num_classes)
        self.activation = nn.Sigmoid() if num_classes == 1 else nn.Identity()

        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight, gain=nn.init.calculate_gain("leaky_relu"))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = nn.LeakyReLU(0.2)(x)
        x = self.dropout(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = nn.LeakyReLU(0.2)(x)
        x = self.dropout(x)

        x = self.fc3(x)
        x = self.bn3(x)
        x = nn.LeakyReLU(0.2)(x)
        x = self.dropout(x)

        x = self.fc_out(x)
        x = self.activation(x)
        return x