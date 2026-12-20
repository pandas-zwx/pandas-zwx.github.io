---
title: Transformer
date: 2026-06-12 15:53:29
categories:
  - 机器学习(搬运自我的简书)
tags:
  - Transformer
mathjax: true
---


这部分的内容是在 2025年 10 月发布在简书上的，现在搬运到我的 blog 上面。


# 参数量
模型参数量: 39,876,655。

<!-- more -->

# 代码

##1 config.py
```
import torch

# 超参数
INPUT_DIM = None
OUTPUT_DIM = None
D_MODEL = 512
NHEAD = 8
NUM_ENCODER_LAYERS = 4
NUM_DECODER_LAYERS = 4 
DIM_FEEDFORWARD = 2048
DROPOUT = 0.1
BATCH_SIZE = 128
N_EPOCHS = 100
CLIP = 1
LEARNING_RATE = 0.0005
MAX_SEQ_LENGTH = 100

# 设备配置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 模型保存路径
MODEL_SAVE_PATH = 'transformer-model.pt'


```


##2 utils.py
```
import spacy
import torch
from torch.nn.utils.rnn import pad_sequence
from torchtext.vocab import Vocab
from collections import Counter
import torchtext

# 初始化spacy
try:
    spacy_en = spacy.load('en_core_web_sm')
    spacy_de = spacy.load('de_core_news_sm')
except OSError:
    print("请先安装spacy语言模型:")
    print("python -m spacy download en_core_web_sm")
    print("python -m spacy download de_core_news_sm")
    exit()

def tokenize_en(text):
    return [token.text for token in spacy_en.tokenizer(text)]

def tokenize_de(text):
    return [token.text for token in spacy_de.tokenizer(text)]

def yield_tokens(data_iter, tokenizer, lang):
    for example in data_iter:
        yield tokenizer(example[lang])

def build_vocab_compatible(data_iter, tokenizer, lang, min_freq=2):
    counter = Counter()
    for token in yield_tokens(data_iter, tokenizer, lang):
        counter.update(token)
    
    if hasattr(torchtext.vocab, 'build_vocab_from_iterator'):
        vocab = Vocab(counter,
                     min_freq=min_freq,
                     specials=['<unk>', '<pad>', '<sos>', '<eos>'])
    else:
        vocab = Vocab(counter,
                     min_freq=min_freq,
                     specials=['<unk>', '<pad>', '<sos>', '<eos>'])
        vocab.set_default_index(vocab['<unk>'])
    
    return vocab

def collate_fn(batch, src_vocab, trg_vocab):
    src_batch, trg_batch = [], []
    for example in batch:
        src = torch.tensor([src_vocab[token] for token in ['<sos>'] + tokenize_de(example['de']) + ['<eos>']])
        trg = torch.tensor([trg_vocab[token] for token in ['<sos>'] + tokenize_en(example['en']) + ['<eos>']])
        src_batch.append(src)
        trg_batch.append(trg)

    src_batch = pad_sequence(src_batch, padding_value=src_vocab['<pad>'])
    trg_batch = pad_sequence(trg_batch, padding_value=trg_vocab['<pad>'])
    return src_batch, trg_batch
```


##3 model.py
```
import torch
import torch.nn as nn
import numpy as np
from config import device, D_MODEL, DROPOUT, MAX_SEQ_LENGTH

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

class Transformer(nn.Module):
    def __init__(self, src_vocab_size, trg_vocab_size, d_model=512, nhead=8, 
                num_encoder_layers=4, num_decoder_layers=4, dim_feedforward=2048, 
                dropout=0.1, max_seq_length=100):
        super(Transformer, self).__init__()
        self.d_model = d_model
        self.embed_src = nn.Embedding(src_vocab_size, d_model)
        self.embed_trg = nn.Embedding(trg_vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_seq_length)
        self.pos_decoder = PositionalEncoding(d_model, dropout, max_seq_length)

        self.transformer = nn.Transformer(
            d_model = d_model,
            nhead = nhead,
            num_encoder_layers = num_encoder_layers,
            num_decoder_layers = num_decoder_layers,
            dim_feedforward = dim_feedforward,
            dropout = dropout,
            batch_first = False
        )
        self.fc_out = nn.Linear(d_model, trg_vocab_size)
        self.src_mask = None
        self.trg_mask = None
        self.memory_mask = None
    
    def generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask
    
    def max_len_mask(self, inp):
        return (inp == 0).transpose(0, 1).to(torch.bool)

    def forward(self, src, trg):
        if self.trg_mask is None or self.trg_mask.size(0) != len(trg):
            self.trg_mask = self.generate_square_subsequent_mask(len(trg)).to(trg.device).to(torch.bool)

        src_pad_mask = self.max_len_mask(src)
        trg_pad_mask = self.max_len_mask(trg)

        src = self.embed_src(src) * np.sqrt(self.d_model)
        trg = self.embed_trg(trg) * np.sqrt(self.d_model)

        src = self.pos_encoder(src)
        trg = self.pos_decoder(trg)

        output = self.transformer(src, 
                                trg,
                                src_mask=None,
                                tgt_mask=self.trg_mask,
                                memory_mask=None,
                                src_key_padding_mask=src_pad_mask,
                                tgt_key_padding_mask=trg_pad_mask,
                                memory_key_padding_mask=src_pad_mask)
        output = self.fc_out(output)

        return output
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

```


##4 train.py
```
import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from datasets import load_from_disk
from model import Transformer
from utils import build_vocab_compatible, tokenize_de, tokenize_en, collate_fn
from config import *
import random
import matplotlib.pyplot as plt

# 加载数据
ds = load_from_disk("multi30k_local")

# 构建词汇表
src_vocab = build_vocab_compatible(ds['train'], tokenize_de, 'de', min_freq=2)
trg_vocab = build_vocab_compatible(ds['train'], tokenize_en, 'en', min_freq=2)

# 初始化全局配置
INPUT_DIM = len(src_vocab)
OUTPUT_DIM = len(trg_vocab)

# 数据加载器
train_loader = DataLoader(ds['train'], batch_size=BATCH_SIZE, shuffle=True, 
                         collate_fn=lambda x: collate_fn(x, src_vocab, trg_vocab))
valid_loader = DataLoader(ds['validation'], batch_size=BATCH_SIZE, 
                         collate_fn=lambda x: collate_fn(x, src_vocab, trg_vocab))
test_loader = DataLoader(ds['test'], batch_size=BATCH_SIZE, 
                        collate_fn=lambda x: collate_fn(x, src_vocab, trg_vocab))

def train(model, iterator, optimizer, criterion, clip):
    model.train()
    epoch_loss = 0
    
    for src, trg in tqdm(iterator, desc='Training'):
        src, trg = src.to(device), trg.to(device)
        optimizer.zero_grad()
        
        output = model(src, trg[:-1])
        output = output.view(-1, output.shape[-1])
        trg = trg[1:].view(-1)
        
        loss = criterion(output, trg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        epoch_loss += loss.item()
    
    return epoch_loss / len(iterator)

def evaluate(model, iterator, criterion):
    model.eval()
    epoch_loss = 0
    
    with torch.no_grad():
        for src, trg in tqdm(iterator, desc='Evaluating'):
            src, trg = src.to(device), trg.to(device)
            output = model(src, trg[:-1])
            
            output = output.view(-1, output.shape[-1])
            trg = trg[1:].view(-1)
            
            loss = criterion(output, trg)
            epoch_loss += loss.item()
    
    return epoch_loss / len(iterator)


def draw_plot(train_losses, val_losses):
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss', color='r')
    plt.plot(val_losses, label='Validation Loss', color='b')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('loss_curve.png')  
    print("Loss curve saved to loss_curve.png")

if __name__ == "__main__":
    random.seed(42)
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic = True
    # 初始化模型
    model = Transformer(
        INPUT_DIM, OUTPUT_DIM, D_MODEL, NHEAD, 
        NUM_ENCODER_LAYERS, NUM_DECODER_LAYERS, 
        DIM_FEEDFORWARD, DROPOUT, MAX_SEQ_LENGTH
    ).to(device)
    
    print(f"模型参数量: {model.count_parameters():,}")

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss(ignore_index=trg_vocab['<pad>'])

    best_valid_loss = float('inf')

    train_losses = []
    val_losses = []
    
    for epoch in range(N_EPOCHS):
        train_loss = train(model, train_loader, optimizer, criterion, CLIP)
        train_losses.append(train_loss)
        
        valid_loss = evaluate(model, valid_loader, criterion)
        val_losses.append(valid_loss)
        
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
        
        print(f'Epoch: {epoch+1:02}')
        print(f'\tTrain Loss: {train_loss:.3f}')
        print(f'\t Val. Loss: {valid_loss:.3f}')
        
    
    draw_plot(train_losses, val_losses)
    model.load_state_dict(torch.load(MODEL_SAVE_PATH))
    test_loss = evaluate(model, test_loader, criterion)
    print(f'Test Loss: {test_loss:.3f}')
```


##5 translate.py
```
from model import Transformer
from utils import tokenize_de
from config import device, MODEL_SAVE_PATH
from datasets import load_from_disk
import torch
from config import *
from utils import build_vocab_compatible, tokenize_de, tokenize_en, collate_fn

# 加载数据和词汇表
ds = load_from_disk("multi30k_local")
src_vocab = build_vocab_compatible(ds['train'], tokenize_de, 'de', min_freq=2)
trg_vocab = build_vocab_compatible(ds['train'], tokenize_en, 'en', min_freq=2)

# 加载模型
model = Transformer(
    len(src_vocab), len(trg_vocab), D_MODEL, NHEAD, 
    NUM_ENCODER_LAYERS, NUM_DECODER_LAYERS, 
    DIM_FEEDFORWARD, DROPOUT, MAX_SEQ_LENGTH
).to(device)
model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))

def translate_sentence(sentence, max_len=50):
    model.eval()
    tokens = ['<sos>'] + tokenize_de(sentence) + ['<eos>']
    src_indexes = [src_vocab[token] for token in tokens]
    src_tensor = torch.LongTensor(src_indexes).unsqueeze(1).to(device)
    
    trg_indexes = [trg_vocab['<sos>']]
    
    for i in range(max_len):
        trg_tensor = torch.LongTensor(trg_indexes).unsqueeze(1).to(device)
        
        with torch.no_grad():
            output = model(src_tensor, trg_tensor)
        
        pred_token = output.argmax(2)[-1, :].item()
        trg_indexes.append(pred_token)
        
        if pred_token == trg_vocab['<eos>']:
            break
    
    trg_tokens = [trg_vocab.itos[i] for i in trg_indexes[1:-1]]
    return ' '.join(trg_tokens)

if __name__ == "__main__":
    examples = [
        "Ein Mann läuft auf der Straße.",
        "Eine Frau liest ein Buch.",
        "Kinder spielen im Park.",
        "Ein Mann läuft auf der Straße und ein Hund folgt ihm.",
        "Ein kleines Mädchen malt ein Bild.",
        "Der Himmel ist blau und die Sonne scheint.",
        "Eine schwarze Frau und ein weißer Mann arbeiten in einer Fabrikumgebung und packen Gläser mit Kerzen in Kartons.",
        "Zwei Kinder spielen mit einem Ball im Garten.",
        "Das Wetter ist heute sehr schön und die Vögel singen.",
        "Ein älterer Herr sitzt auf einer Bank und füttert die Tauben.",
        "Die Katze liegt auf dem Sofa und schläft.",
        "Ein Junge fährt mit seinem Fahrrad durch die Stadt.",
        "Eine Gruppe von Menschen tanzt auf einer Party.",
        "Der Lehrer erklärt den Schülern die Mathematikaufgaben.",
        "Das Kind baut eine Sandburg am Strand.",
        "Eine Frau kocht in der Küche und bereitet das Abendessen zu.",
        "Der Hund bellt laut, als der Postbote ankommt.",
        "Ein Paar spaziert Hand in Hand im Park.",
        "Die Kinder lachen und spielen im Schnee.",
        "Ein Musiker spielt Gitarre auf der Straße."
    ]

    for ex in examples:
        translation = translate_sentence(ex)
        print(f"德文: {ex}")
        print(f"英文: {translation}\n")
```


# 训练过程
```
python train.py
```

<figure>
  <img src="loss.png" alt="loss.png">
  <figcaption>图1 loss.png</figcaption>
</figure>

可以看到随着epoch的增多，训练的损失不断下降，val的损失刚开始下降，然后随着epoch的增多，validation loss也开始增加，说明过拟合了，不过我们取最低的val_loss的模型为best model。


# 推理
```
python translate.py
```
```
德文: Ein Mann läuft auf der Straße.
英文: A man walking on the street .

德文: Eine Frau liest ein Buch.
英文: A woman reads a book .

德文: Kinder spielen im Park.
英文: Children playing in a park .

德文: Ein Mann läuft auf der Straße und ein Hund folgt ihm.
英文: A man and a dog run across the street while a man follows .

德文: Ein kleines Mädchen malt ein Bild.
英文: A little kid is coloring a picture .

德文: Der Himmel ist blau und die Sonne scheint.
英文: The sun raises the blue sky .

德文: Eine schwarze Frau und ein weißer Mann arbeiten in einer Fabrikumgebung und packen Gläser mit Kerzen in Kartons.
英文: A white woman and a black man working with jars in a factory setting .

德文: Zwei Kinder spielen mit einem Ball im Garten.
英文: Two children playing with a ball in the garden .

德文: Das Wetter ist heute sehr schön und die Vögel singen.
英文: The New York <unk> is singing and playing the accordion .

德文: Ein älterer Herr sitzt auf einer Bank und füttert die Tauben.
英文: An older gentleman sitting on a bench and smokes a cigarette .

德文: Die Katze liegt auf dem Sofa und schläft.
英文: The cat is laying on the couch and sleeping .

德文: Ein Junge fährt mit seinem Fahrrad durch die Stadt.
英文: A boy rides his bike through the city .

德文: Eine Gruppe von Menschen tanzt auf einer Party.
英文: A group of people dancing at a party .

德文: Der Lehrer erklärt den Schülern die Mathematikaufgaben.
英文: The teacher is shacking the picture of students who is making the teacher .

德文: Das Kind baut eine Sandburg am Strand.
英文: The child is using a sand sculpture on the beach .

德文: Eine Frau kocht in der Küche und bereitet das Abendessen zu.
英文: A woman cooking up meat in the kitchen preparing the dish .

德文: Der Hund bellt laut, als der Postbote ankommt.
英文: The dog crouches while the owner watches .

德文: Ein Paar spaziert Hand in Hand im Park.
英文: A couple holding hands in a park .

德文: Die Kinder lachen und spielen im Schnee.
英文: The children are playing and laughing in the snow .

德文: Ein Musiker spielt Gitarre auf der Straße.
英文: A musician playing the guitar on the street .

```