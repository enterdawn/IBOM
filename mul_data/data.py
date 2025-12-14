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
from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms

class MultiModalDataset(Dataset):
    def __init__(self, text, image_path, labels):
        self.text_data = text
        self.image_data = image_path
        self.labels = labels
        
        self.image_transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        text = self.text_data[idx]
        
        # image = Image.open(self.image_data[idx]).convert("RGB") 
        # image_tensor = self.image_transform(image)
        
        label = self.labels[idx]
        return text, self.image_data[idx], label


def get_dataset(data_path):
    data = json.load(open(data_path, 'r', encoding='utf-8'))
    texts = []
    images = []
    labels = []
    for item in data:
        texts.append(item['conversations'][0]['value'])
        images.append(item['image'])
        labels.append(int(item['conversations'][1]['value']))
    # 8:1:1随机划分训练集、验证集和测试集
    train_texts, temp_texts, train_images, temp_images, train_labels, temp_labels = train_test_split(
        texts, images, labels, test_size=0.2, random_state=42)
    val_texts, test_texts, val_images, test_images, val_labels, test_labels = train_test_split(
        temp_texts, temp_images, temp_labels, test_size=0.5, random_state=42)
    train_dataset = MultiModalDataset(train_texts, train_images, train_labels)
    val_dataset = MultiModalDataset(val_texts, val_images, val_labels)
    test_dataset = MultiModalDataset(test_texts, test_images, test_labels)
    return train_dataset, val_dataset, test_dataset

def get_dataset_mmsd(data_path):
    for i in ["train.json","valid.json","test.json"]:
        data = json.load(open(os.path.join(data_path,"text_json_final",i), 'r', encoding='utf-8'))
        texts = []
        images = []
        labels = []
        #[{"image_id": 840006160660983809, "text": "<user> thanks for showing up for our appointment today .", "label": 1}
        for item in data:
            texts.append(item['text'])
            images.append(os.path.join(data_path,"dataset_image",str(item['image_id'])+".jpg"))
            labels.append(int(item['label']))
        if i=="train.json":
            train_dataset = MultiModalDataset(texts, images, labels)
        elif i=="valid.json":
            val_dataset = MultiModalDataset(texts, images, labels)
        else:
            test_dataset = MultiModalDataset(texts, images, labels)
    return train_dataset, val_dataset, test_dataset
def get_dmsd_ood_dataset(data_path):
    ##[{"image_id": 840006160660983809, "text": "<user> thanks for showing up for our appointment today .", "label": 1}
    data = json.load(open(os.path.join(data_path,"reddit_test.json"), 'r', encoding='utf-8'))
    texts = []
    images = []
    labels = []
    for line in data:
        texts.append(line['text'])
        images.append(os.path.join(data_path,"images",str(line['image_id'])+".jpg"))
        labels.append(int(line['label']))
    return MultiModalDataset(texts, images, labels)

def get_dataset_sarcnet(data_path):
    df_train = pd.read_csv(data_path+"/SarcNetTrain.csv", encoding='gbk')
    df_test = pd.read_csv(data_path+"/SarcNetTest.csv", encoding='gbk')
    df_val = pd.read_csv(data_path+"/SarcNetVal.csv", encoding='gbk')
    texts = []
    images = []
    labels = []
    for index, row in df_train.iterrows():
        texts.append(row['Text'])
        images.append(os.path.join(data_path,"Image",str(row['Imagepath'])))
        labels.append(int(row['Multi_label']))
    train_dataset = MultiModalDataset(texts, images, labels)
    texts = []
    images = []
    labels = []
    for index, row in df_val.iterrows():
        texts.append(row['Text'])
        images.append(os.path.join(data_path,"Image",str(row['Imagepath'])))
        labels.append(int(row['Multi_label']))
    val_dataset = MultiModalDataset(texts, images, labels)
    texts = []
    images = []
    labels = []
    for index, row in df_test.iterrows():
        texts.append(row['Text'])
        images.append(os.path.join(data_path,"Image",str(row['Imagepath'])))
        labels.append(int(row['Multi_label']))
    test_dataset = MultiModalDataset(texts, images, labels)

    return train_dataset, val_dataset, test_dataset

def get_dataset_toxi(data_path):
    #{"path":"1936.jpg","text":"妈妈：如果你朋友从悬崖上 跳下来，你也会跳吗！ 我：我会先跳！ 我媽: ","meme_discription":"一只单眼、黄色的卡通鱼表情疑惑。","text_discription":"这是一段幽默的对话，表达了孩子对妈妈常规教育方式的调侃和反驳。","label":0,"type":0,"text_modal":0,"image_modal":0,"target":0}
    for f in ["test_data_discription_2.0.json","train_data_discription_2.0.json"]:
        data = json.load(open(os.path.join(data_path,f), 'r', encoding='utf-8'))
        texts = []
        images = []
        labels = []
        for item in data:
            texts.append(item['text'])
            images.append(os.path.join(data_path,"meme",item['path']))
            labels.append(int(item['label']))
        if f=="train_data_discription_2.0.json":
            train_dataset = MultiModalDataset(texts, images, labels)
        else:
            test_dataset = MultiModalDataset(texts, images, labels)
    return train_dataset, None, test_dataset