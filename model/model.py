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
from timm.layers import PatchEmbed
import math
from .trar import DynRT_ED
from transformers import CLIPProcessor, CLIPModel
from peft import LoraConfig,LoraModel

def last_token_pool(last_hidden_states: Tensor,
                 attention_mask: Tensor) -> Tensor:
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


def get_detailed_instruct(task_description: str, query: str) -> str:
    return f'Instruct: {task_description}\nQuery:{query}'
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-8):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(d))

    def forward(self, x):
        norm_x = x.norm(2, dim=-1, keepdim=True)
        rms_x = norm_x * (x.size(-1) ** -0.5)
        x = x / (rms_x + self.eps)
        return x * self.scale
    
def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)
def apply_rotary_pos_emb(q, k, q_embed, k_embed):
    # q, k: [batch_size, seq_len, num_heads, head_dim]
    # cos, sin: [seq_len, head_dim]
    q_cos , q_sin = q_embed
    k_cos , k_sin = k_embed
    q_embed = (q * q_cos) + (rotate_half(q) * q_sin)
    k_embed = (k * k_cos) + (rotate_half(k) * k_sin)
    return q_embed, k_embed
class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=2048):
        super(RotaryEmbedding, self).__init__()
        self.dim = dim
        #inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        inv_freq = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.max_position_embeddings = max_position_embeddings

    def forward(self, x, seq_len=None):
        if seq_len is None:
            seq_len = x.size(1)
        t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
        freqs = torch.einsum("i , j -> i j", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()
        sin = emb.sin()
        return cos, sin

class TransformerBlock(nn.Module):
    def __init__(self,num_heads,embed_dim,dropout=0.05):
        super(TransformerBlock,self).__init__()
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.o_proj = nn.Linear(embed_dim, embed_dim)
        
        self.x_norm = RMSNorm(embed_dim)
        self.y_norm = RMSNorm(embed_dim)
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim**-0.5
        if (self.head_dim * num_heads) != embed_dim:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        self.x_norm = RMSNorm(embed_dim)
        self.up_proj = nn.Linear(embed_dim, embed_dim*3)
        self.gate_proj = nn.Linear(embed_dim, embed_dim*3)
        self.down_proj = nn.Linear(embed_dim*3, embed_dim)
        self.act = nn.SiLU()
        
    def forward(self,x,y,mask=None,q_pos_emb=None,k_pos_emb=None):
        if mask is not None:
            #反转mask
            mask = mask.int()
            mask = mask==0
        # print(x.shape)
        # print(mask.shape)
        
        batch_size, seq_len, embed_dim = x.size()
        k_batch_size, k_seq_len, k_embed_dim = y.size()
        residual = x
        x = self.x_norm(x)
        y = self.y_norm(y)
        # 构建mask
        new_mask = None
        if mask is not None:
            new_mask = mask.unsqueeze(1).unsqueeze(1).expand(batch_size,self.num_heads, seq_len, k_seq_len)
        q = self.q_norm(self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(y).view(k_batch_size, k_seq_len, self.num_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(y).view(k_batch_size, k_seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        #应用rotary position embedding
        if q_pos_emb is not None and k_pos_emb is not None:
            q, k = apply_rotary_pos_emb(q, k, q_pos_emb, k_pos_emb)

        x = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=new_mask, dropout_p=(0.1 if self.training else 0.0), is_causal=True)
        x = x.contiguous().view(batch_size, seq_len, embed_dim)
        attn_output = self.o_proj(x)

        x = attn_output

        ff_output = self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))
        x = self.x_norm(ff_output)
        return ff_output

class Transformer_Decoder_Block(nn.Module):
    def __init__(self,num_heads,embed_dim,dropout=0.05):
        super(Transformer_Decoder_Block,self).__init__()
        self.attention = nn.MultiheadAttention(embed_dim=embed_dim,num_heads=num_heads,dropout=dropout,batch_first=True)
        self.q_norm = RMSNorm(embed_dim)
        self.k_norm = RMSNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim,embed_dim*4),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim*4,embed_dim),
            nn.Dropout(dropout)
        )
    def forward(self,x,y,mask=None,causal_mask=None,pos_emb=None):
        if mask is not None:
            #反转mask
            mask = mask.int()
            mask = mask==0
        if causal_mask is None:
            causal_mask = torch.triu(torch.ones(x.shape[1], x.shape[1]), diagonal=1)
            causal_mask = causal_mask.masked_fill(causal_mask == 1, float('-1e10'))
        # print(x.shape)
        # print(mask.shape)
        x = self.norm1(x)
        y = self.norm1(y)
        attn_output, _ = self.attention(x, y, y, key_padding_mask=mask,attn_mask=causal_mask)
        x = x + attn_output
        ff_output = self.ff(x)
        x = self.norm2(x + ff_output)
        return x

class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dy_weight_opt = nn.Linear(in_features, 1,bias=False)
        nn.init.ones_(self.dy_weight_opt.weight)
        self.weight = nn.Parameter(torch.randn(in_features, out_features), requires_grad=True)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features), requires_grad=True)
        else:
            self.register_parameter('bias', None)

    def forward(self, text, adj):
        hidden = torch.matmul(text.float(), self.weight)
        weights = self.dy_weight_opt(text).squeeze(-1)
        weights = F.sigmoid(weights)+1
        # # print(adj.shape, weights.shape)

        # adj = torch.mul(adj,weights.unsqueeze(1).expand_as(adj))
        
        denom = torch.sum(adj, dim=2, keepdim=True) + 1

        #print(adj.shape)
        #print(hidden.shape)
        output = torch.matmul(adj.float(), hidden.float()) / denom.float()
        if self.bias is not None:
            return (output + self.bias).float()
        else:
            return output.float()



class balance(nn.Module):
    def __init__(self,feature_dim):
        super(balance,self).__init__()
        self.q_proj = nn.Linear(feature_dim, feature_dim,bias=False)
        self.k_proj = nn.Linear(feature_dim, feature_dim,bias=False)
        self.v_proj = nn.Linear(feature_dim, feature_dim,bias=False)

        nn.init.ones_(self.q_proj.weight)
        nn.init.ones_(self.k_proj.weight)
        nn.init.ones_(self.v_proj.weight)

    def forward(self,x):
        query = self.q_proj(x)
        key = self.k_proj(x)
        value = self.v_proj(x)
        scores = torch.matmul(query, key.transpose(-2, -1)) / np.sqrt(x.size(-1))
        attn = F.softmax(scores, dim=-1)
        attn = torch.matmul(attn, value)

        return attn
class Cross_attention(nn.Module):
    def __init__(self, d_model, n_heads, d_keys=None, d_llm=None, attention_dropout=0.01):
        super(Cross_attention, self).__init__()

        d_keys = d_keys or (d_model // n_heads)

        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.value_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.out_projection = nn.Linear(d_keys * n_heads, d_llm)
        self.n_heads = n_heads
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, target_embedding, source_embedding, value_embedding):
        B, L, _ = target_embedding.shape
        S, _ = source_embedding.shape
        H = self.n_heads

        target_embedding = self.query_projection(target_embedding).view(B, L, H, -1)
        source_embedding = self.key_projection(source_embedding).view(S, H, -1)
        value_embedding = self.value_projection(value_embedding).view(S, H, -1)

        out = self.reprogramming(target_embedding, source_embedding, value_embedding)

        out = out.reshape(B, L, -1)

        return self.out_projection(out)

    def reprogramming(self, target_embedding, source_embedding, value_embedding):
        B, L, H, E = target_embedding.shape

        scale = 1. / math.sqrt(E)

        scores = torch.einsum("blhe,she->bhls", target_embedding, source_embedding)

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        reprogramming_embedding = torch.einsum("bhls,she->blhe", A, value_embedding)

        return reprogramming_embedding
    

class MultiSourceAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction, 1),
            nn.ReLU(),
            nn.Conv2d(in_channels // reduction, in_channels, 1),
            nn.Sigmoid()
        )
        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )
    def forward(self, x):
        # x: [B, C, H, W] concat特征
        ca = self.channel_att(x) * x
        avg_out = torch.mean(ca, dim=1, keepdim=True)
        max_out, _ = torch.max(ca, dim=1, keepdim=True)
        sa = self.spatial_att(torch.cat([avg_out, max_out], dim=1))
        return ca * sa

class MultiModalModel(nn.Module):
    def __init__(self, text_model_name='./pretrain/qwen3-embedd', num_classes=3, transformer_layers=4, gcn_layers=4, num_heads=8, embed_dim=1024, dropout=0.1):
        super(MultiModalModel, self).__init__()
        
        # Text model
        self.num_classes=num_classes
        # self.text_model_name=text_model_name
        # self.text_model = AutoModel.from_pretrained(text_model_name, torch_dtype=torch.bfloat16 if "qwen" in text_model_name else torch.float32)
        # self.tokenizer = AutoTokenizer.from_pretrained(text_model_name)
        # if "qwen" not in text_model_name:
        #     self.text_linear = nn.Linear(self.text_model.config.hidden_size, embed_dim)

        
        
        # # Image model
        # self.image_embedd = PatchEmbed(img_size=512, patch_size=16, in_chans=3, embed_dim=embed_dim)
        # self.image_model_blocks = nn.ModuleList([
        #     TransformerBlock(num_heads=num_heads, embed_dim=embed_dim, dropout=dropout)
        #     for _ in range(transformer_layers)
        # ])

        self.clip_model = CLIPModel.from_pretrained("/root/model/clip-vit-large-patch14-336").cuda()
        self.clip_processor = CLIPProcessor.from_pretrained("/root/model/clip-vit-large-patch14-336")
        config = LoraConfig(
            r=64, lora_alpha=64, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",target_modules=["q_proj","k_proj","v_proj","out_proj","fc1","fc2"]
        )
        print(self.clip_model)
        self.clip_model = LoraModel(self.clip_model, config, "default")




        self.image_linear = nn.Linear(1024, embed_dim)
        # if "qwen" in text_model_name:
        #     self.word_embeddings = self.text_model.model.embeddings.embed_tokens.weight
        # else:
        #     self.word_embeddings = self.text_model.embeddings.word_embeddings.weight
        # self.vocab_size = self.word_embeddings.shape[0]
        # self.mapping_layer = nn.Linear(self.vocab_size, embed_dim)
        # self.mapping_dim = nn.Linear(self.text_model.config.hidden_size, embed_dim)
        # self.cross_attn = Cross_attention(1024,8,32,1024,dropout)

        # Transformer blocks for fusion

        self.rotary_emb = RotaryEmbedding(embed_dim//num_heads, max_position_embeddings=2048)
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(num_heads=num_heads, embed_dim=embed_dim, dropout=dropout) 
            for _ in range(transformer_layers)
        ])
        self.gcn_blocks = nn.ModuleList([
            GraphConvolution(embed_dim, embed_dim)
            for _ in range(gcn_layers)
        ])
        self.all_gcn = GraphConvolution(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

        #self.bal = balance(embed_dim*5)

        # Classification head


        self.classifier = nn.Sequential(
            # nn.LayerNorm(embed_dim*5),
            # nn.Linear(embed_dim*5, embed_dim*3),

            
            nn.LayerNorm(embed_dim*5),
            nn.Linear(embed_dim*5, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim*5),
            nn.Dropout(dropout),
            nn.LayerNorm(embed_dim*5),
            nn.Linear(embed_dim*5, num_classes)
        )

        self.loss_fn = nn.CrossEntropyLoss()

    def image_forward(self, x):
        n, c, h, w = x.shape
        p = self.image_model.patch_size
        torch._assert(h == self.image_model.image_size, f"Wrong image height! Expected {self.image_model.image_size} but got {h}!")
        torch._asser
        t(w == self.image_model.image_size, f"Wrong image width! Expected {self.image_model.image_size} but got {w}!")
        n_h = h // p
        n_w = w // p

        # (n, c, h, w) -> (n, hidden_dim, n_h, n_w)
        x = self.image_model.conv_proj(x)

        # (n, hidden_dim, n_h, n_w) -> (n, hidden_dim, (n_h * n_w))
        x = x.reshape(n, self.image_model.hidden_dim, n_h * n_w)


        # (n, hidden_dim, (n_h * n_w)) -> (n, (n_h * n_w), hidden_dim)
        # The self attention layer expects inputs in the format (N, S, E)
        # where S is the source sequence length, N is the batch size, E is the
        # embedding dimension
        x = x.permute(0, 2, 1)
        n = x.shape[0]

        # Expand the class token to the full batch
        batch_class_token = self.image_model.class_token.expand(n, -1, -1)
        x = torch.cat([batch_class_token, x], dim=1)
        x = self.image_model.encoder(x)

        return x
        


    def text_forward(self, text):
        text_features = self.text_model.embed_tokens(text['input_ids'])
        # text_features = self.text_model.layers(text_features)
        # residual = text_features
        # text_features = self.text_model.norm(text_features)
        # text_features = self.text_model.rotary_emb(text_features)
        return text_features
        
    def forward(self, text, image, labels=None):
        # Text features

        # if "qwen" in self.text_model_name:
        #     task = 'Given a piece of text, retrieve and answer the emotion expressed by the text, including positive, neutral and negative'
        #     querys=[]
        #     for i in text:
        #         querys.append(get_detailed_instruct(task, i))
        #     batch_dict = self.tokenizer(
        #         querys,
        #         padding=True,
        #         truncation=True,
        #         max_length=1024,
        #         return_tensors="pt",
        #     )
        # else:
        #     batch_dict = self.tokenizer(
        #         text,
        #         padding=True,
        #         truncation=True,
        #         max_length=512,
        #         return_tensors="pt",
        #     )
        # batch_dict.to(self.text_model.device)

        


        # text_features = self.text_model(**batch_dict).last_hidden_state.float()
        # if "qwen" not in self.text_model_name:
        #     text_features = self.text_linear(text_features)
        


        # image_features = self.image_embedd(image.to(self.text_model.device).float())
        # for block in self.image_model_blocks:
        #     image_features = block(image_features, image_features)
        image = [Image.open(img_path).convert("RGB") for img_path in image]

        batch_dict= self.clip_processor(images=image,text=text, return_tensors="pt", padding='max_length', truncation=True,max_length=77).to(self.clip_model.device)


        output = self.clip_model(**batch_dict,output_attentions=True)
        text_features = output['text_model_output']['last_hidden_state']
        image_features = output['vision_model_output']['last_hidden_state']
        text_feature = output['text_model_output']['pooler_output']
        image_feature = output['vision_model_output']['pooler_output']
        text_feature = F.normalize(text_feature,dim=-1)
        image_feature = F.normalize(image_feature,dim=-1)
        image_feature = self.image_linear(image_feature)


        text_features = self.clip_model.text_projection(text_features)
        image_features = self.clip_model.visual_projection(image_features)

        text_features = F.normalize(text_features,dim=-1)
        image_features = F.normalize(image_features,dim=-1)
  

        # source_embeddings = self.mapping_layer(self.word_embeddings.permute(1, 0).float()).permute(1, 0)
        # source_embeddings = self.mapping_dim(source_embeddings)
        # combined_features = self.cross_attn(image_features, source_embeddings, source_embeddings)
        combined_features = torch.cat((image_features, text_features), dim=1)

        position_embeddings = self.rotary_emb(combined_features , seq_len=combined_features.size(1))
        #拼接attention_mask
        mask = torch.ones((image_features.shape[0], image_features.shape[1]), device=image_features.device,dtype=torch.bool)
        combined_mask = torch.cat((mask,batch_dict['attention_mask']), dim=1)

        for block in self.transformer_blocks:
            combined_features = block(combined_features, combined_features,combined_mask,position_embeddings,position_embeddings)
        # Pass through transformer blocks

     
        

        #------------------------------------------------------w/o GCN
        # image_feature = image_features[:, 0]
        # text_feature = last_token_pool(text_features, batch_dict['attention_mask'])
        x = torch.cat((image_feature, text_feature), dim=0)
        #构建邻接矩阵，对于每个特征，图像内部相互连接，文本内部按照mask连接，图像和文本之间不连接
        batch_size = image_features.shape[0]
        adj = torch.zeros((batch_size*2, batch_size*2), device=image_features.device)
        for i in range(batch_size):
            for j in range(batch_size):
                if i != j:
                    adj[i, j] = 1
                    adj[i+batch_size, j+batch_size] = 1
        for gcn in self.gcn_blocks:
            x = gcn(x.unsqueeze(0), adj.unsqueeze(0)).squeeze(0)
            x = self.dropout(x)

        #连接图像和文本特征，但要考虑mask
        # adj_all = torch.zeros((batch_size, total_len, total_len), device=x.device)
        # for i in range(batch_size):
        #     text_mask = batch_dict['attention_mask'][i]
        #     for m in range(text_len):
        #         if text_mask[m]==1:
        #             for n in range(image_len):
        #                 adj_all[i, image_len + m, n] = 1
        #                 adj_all[i, n, image_len + m] = 1

        # x = self.all_gcn(x, adj_all)
        # x = self.gcn3(x.unsqueeze(0), adj.unsqueeze(0)).squeeze(0)

        #分别取出图像和文本的特征
        gcn_image_features = x[ :batch_size].view(batch_size, -1)
        gcn_text_features = x[ batch_size:].view(batch_size, -1)
        # print(gcn_image_features.shape, gcn_text_features.shape)
        #取第一个token作为分类依据
        # gcn_image_features = gcn_image_features[:, 0, :]
        # gcn_text_features = last_token_pool(gcn_text_features, batch_dict['attention_mask'])

        

        #combined_features = torch.cat((image_feature,text_feature, last_token_pool(combined_features,mask) , gcn_image_features , gcn_text_features),dim=1)
        #combined_features = torch.cat((last_token_pool(combined_features,batch_dict['attention_mask']) , gcn_image_features , gcn_text_features),dim=1)
        #combined_features = self.bal(combined_features)

        #combined_features = torch.cat((image_features[:, 0],last_token_pool(text_features, batch_dict['attention_mask'])), dim=1)


        combined_features = torch.cat((text_feature,image_feature,last_token_pool(combined_features,combined_mask), gcn_image_features, gcn_text_features),dim=1)

        logits = self.classifier(combined_features)  # (batch_size, num_classes)
        loss = None
        
        #label to one-hot
        
        if labels is not None:
            labels = torch.tensor(labels).long()
            labels = F.one_hot(labels, num_classes=self.num_classes).float().to(logits.device) 
            loss = self.loss_fn(logits, labels)

        return logits, loss

