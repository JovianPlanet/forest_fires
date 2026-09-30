import os
import pandas as pd
import torch
from torch.utils.data import Dataset

import utils

class FireForestDS(Dataset):
    def __init__(self, algeria_ds, portugal_ds):
        self.xalgeria, self.yalgeria = utils.edit_data_algeria(utils.load_algeria())
        self.xportugal, self.yportugal = utils.edit_data_portugal(utils.load_portugal())
        self.X, self.y = utils.join_ds(self.xalgeria, 
                                       self.xportugal, 
                                       self.yalgeria, 
                                       self.yportugal
        )
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        pass