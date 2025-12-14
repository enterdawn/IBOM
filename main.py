import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoTokenizer, AutoModel
import json
from sklearn.metrics import classification_report
from tqdm import tqdm
import pandas as pd
import numpy as np
import os
import torch.nn.functional as F
import torchvision
from torch import Tensor
from torch.utils.data import DataLoader,Dataset
import random
from model.model import MultiModalModel

from mul_data.data import get_dataset,get_dataset_mmsd,get_dataset_sarcnet,get_dataset_toxi,get_dmsd_ood_dataset
#train_dataset, val_dataset, test_dataset = get_dataset('../result_prompt_three.json')
def setup_seed(seed):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     random.seed(seed)
     torch.backends.cudnn.deterministic = True
setup_seed(42)
#train_dataset, val_dataset, test_dataset = get_dataset_toxi('/root/qwen-notvl-msd/ToxiCN_MM/data')
train_dataset, val_dataset, test_dataset = get_dataset_mmsd('/root/qwen-MSD/mmsd')
ood_dataset = get_dmsd_ood_dataset('/root/vit-trans/ood')
#train_dataset, val_dataset, test_dataset = get_dataset_sarcnet('/root/qwen-MSD/SarcNet Image-Text')
model = MultiModalModel(text_model_name='/root/vit-trans/pretrain/qwen3-embedd', num_classes=2, transformer_layers=4,gcn_layers=2, num_heads=8, embed_dim=768, dropout=0.1)#transformers=3
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

train_loader = DataLoader(train_dataset, batch_size=12, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=30, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=30, shuffle=False)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=5e-2)
epochs = 3
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs*len(train_loader), eta_min=1e-6)



for epoch in range(epochs):
    model.train()
    total_loss = 0
    torch.cuda.empty_cache()
    with tqdm(total=len(train_loader), desc=f'Epoch {epoch+1}/{epochs}', unit='batch') as pbar:
        for texts, images, labels in train_loader:
            logits, loss = model(texts, images, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            pbar.set_postfix(loss=loss.item())
            pbar.update()

            total_loss += loss.item()
    avg_loss = total_loss / len(train_loader)
    print(f'Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}')
    if val_dataset is not None:
        model.eval()
        all_preds = []
        all_labels = []
        with tqdm(total=len(val_loader), desc='Validation', unit='batch') as pbar:
            with torch.no_grad():
                for texts, images, labels in val_loader:
                    logits, _ = model(texts, images, None)
                    preds = logits.argmax(dim=-1)
                    #preds = (logits.squeeze(-1) > 0.5).long()
                    all_preds.extend(preds.cpu().numpy())
                    pbar.update()
                    all_labels.extend(labels.cpu().numpy())
        report = classification_report(all_labels, all_preds, digits=4)
        print(f'Validation Classification Report:\n{report}')
    f=open("output.txt","w")
    with torch.no_grad():
        with tqdm(total=len(test_loader), desc='Testing', unit='batch') as pbar:
            model.eval()
            all_preds = []
            all_labels = []
            for texts, images, labels in test_loader:
                logits, _ = model(texts, images, None)
                preds = logits.argmax(dim=-1)
                #preds = (logits.squeeze(-1) > 0.5).long()
                all_preds.extend(preds.cpu().numpy())
                pbar.update()
                all_labels.extend(labels.cpu().numpy())
                for i in range(len(labels)):
                    f.write(texts[i] + "\t" + str(labels[i].item()) + "\t" + str(preds[i].item()) + "\n")
        report = classification_report(all_labels, all_preds, digits=4)
        print(f'Test Classification Report:\n{report}')
    f.close()
    with torch.no_grad():
        ood_loader = DataLoader(ood_dataset, batch_size=30, shuffle=False)
        with tqdm(total=len(ood_loader), desc='OOD Testing', unit='batch') as pbar:
            model.eval()
            all_preds = []
            all_labels = []
            for texts, images, labels in ood_loader:
                logits, _ = model(texts, images, None)
                preds = logits.argmax(dim=-1)
                #preds = (logits.squeeze(-1) > 0.5).long()
                all_preds.extend(preds.cpu().numpy())
                pbar.update()
                all_labels.extend(labels.cpu().numpy())
        report = classification_report(all_labels, all_preds, digits=4)
        print(f'OOD Test Classification Report:\n{report}')
