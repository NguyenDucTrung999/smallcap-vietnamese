from torch.utils.data import Dataset
from PIL import Image
import torch
import json
import h5py
import bisect
import os
import pandas as pd

CAPTION_LENGTH = 25
SIMPLE_PREFIX = "Ảnh này thể hiện: "

def prep_strings(text, tokenizer, template=None, retrieved_caps=None, k=None, is_test=False, max_length=None, entities=None, actions=None):

    if is_test:
        padding = False
        truncation = False
    else:
        padding = True 
        truncation = True
    
    if retrieved_caps is not None:
        infix = '\n\n'.join(retrieved_caps[:k]) + '.'
        prefix = template.replace('||', infix)
        
        # Tiêm thông tin Entities và Actions
        ents_str = ", ".join(entities) if entities and len(entities) > 0 else "không rõ"
        acts_str = actions if actions else "không rõ"
        prefix = prefix.replace('{ENTITIES}', ents_str).replace('{ACTIONS}', acts_str)
    else:
        prefix = SIMPLE_PREFIX

    prefix_ids = tokenizer.encode(prefix)
    len_prefix = len(prefix_ids)

    text_ids = tokenizer.encode(text, add_special_tokens=False)
    if truncation:
        text_ids = text_ids[:CAPTION_LENGTH]
    
    # Ghép prefix và text
    input_ids = prefix_ids + text_ids if not is_test else prefix_ids

    # Tạo nhãn (Labels)
    # Token đầu tiên của prefix không cần dự đoán (-100)
    label_ids = [-100] * (len_prefix - 1) + text_ids + [tokenizer.eos_token_id] 

    # --- SỬA LỖI: CẮT NGẮN NẾU QUÁ DÀI (TRUNCATION) ---
    if truncation and max_length is not None:
        if len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
            label_ids = label_ids[:max_length] # Cắt label tương ứng
    # --------------------------------------------------

    if padding:
        input_ids += [tokenizer.pad_token_id] * (max_length - len(input_ids))
        label_ids += [-100] * (max_length - len(label_ids))
    
    if is_test:
        return input_ids
    else:  
        return input_ids, label_ids

def postprocess_preds(pred, tokenizer):
    # Tìm marker cuối cùng của prompt (không phân biệt hoa/thường)
    # Why: template.txt dùng "ảnh này thể hiện:" (thường) sau dấu phẩy
    marker = "ảnh này thể hiện:"
    lower_pred = pred.lower()
    marker_pos = lower_pred.rfind(marker)
    if marker_pos != -1:
        pred = pred[marker_pos + len(marker):].strip()
    else:
        # Fallback: thử cắt bằng SIMPLE_PREFIX
        pred = pred.split(SIMPLE_PREFIX)[-1]
    
    pred = pred.replace(tokenizer.pad_token, '')
    if pred.startswith(tokenizer.bos_token):
        pred = pred[len(tokenizer.bos_token):]
    if pred.endswith(tokenizer.eos_token):
        pred = pred[:-len(tokenizer.eos_token)]
    return pred

class TrainDataset(Dataset):
    def __init__(self, df, features_path, tokenizer, rag=False, template_path=None, k=None, max_caption_length=25, is_train=False):
        self.df = df
        self.tokenizer = tokenizer
        self.features = h5py.File(features_path, 'r')
        self.max_target_length = max_caption_length
        self.is_train = is_train

        if rag:
            # SỬA LỖI: Thêm encoding='utf-8'
            self.template = open(template_path, 'r', encoding='utf-8').read().strip() + ' '
            self.max_target_length = (max_caption_length  # target caption
                                     + max_caption_length * k # retrieved captions
                                     + len(tokenizer.encode(self.template)) # template
                                     + len(tokenizer.encode('\n\n')) * (k-1) # separator between captions
                                     + 20 # Bù trừ token cho Entities và Actions
                                     )
            assert k is not None 
            self.k = k
        self.rag = rag

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        text = self.df['text'][idx]
        if self.rag: 
            caps = self.df['caps'][idx]
            ents = self.df.get('entities', pd.Series([[]] * len(self.df)))[idx]
            acts = self.df.get('actions', pd.Series([""] * len(self.df)))[idx]
            
            # --- Random Dropout Multi-Modal (chỉ áp dụng lúc Train) ---
            if self.is_train:
                import random
                if random.random() < 0.30:  # 30% giấu FAISS
                    caps = []
                if random.random() < 0.10:  # 10% giấu YOLO
                    ents = []
                if random.random() < 0.15:  # 15% giấu ActionCLIP
                    acts = ""
            
            decoder_input_ids, labels = prep_strings(text, self.tokenizer, template=self.template,
                                                     retrieved_caps=caps, k=self.k, max_length=self.max_target_length,
                                                     entities=ents, actions=acts)
        else:
            decoder_input_ids, labels = prep_strings(text, self.tokenizer, max_length=self.max_target_length)
        # load precomputed features
        encoder_outputs = self.features[self.df['cocoid'][idx]][()]
        encoding = {"encoder_outputs": torch.tensor(encoder_outputs), 
                    "decoder_input_ids": torch.tensor(decoder_input_ids),
                    "labels": torch.tensor(labels)}

        return encoding


def load_data_for_training(annot_path, caps_path=None, entities_path=None, actions_path=None):
    # SỬA LỖI: Thêm encoding='utf-8'
    annotations = json.load(open(annot_path, 'r', encoding='utf-8'))['images']
    if caps_path is not None:
        # SỬA LỖI: Thêm encoding='utf-8'
        retrieved_caps = json.load(open(caps_path, 'r', encoding='utf-8'))
        
    entities_dict = {}
    if entities_path and os.path.exists(entities_path):
        entities_dict = json.load(open(entities_path, 'r', encoding='utf-8'))
        
    actions_dict = {}
    if actions_path and os.path.exists(actions_path):
        actions_dict = json.load(open(actions_path, 'r', encoding='utf-8'))
    
    data = {'train': [], 'val': []}

    for item in annotations:
        file_name = item['filename']
        if caps_path is not None:
            # Map ID sang String để tránh lỗi key
            cocoid_str = str(item['cocoid'])
            if cocoid_str in retrieved_caps:
                caps = retrieved_caps[cocoid_str]
            else:
                caps = [] # Fallback nếu không tìm thấy caption
        else:
            caps = None
            
        cocoid_str = str(item['cocoid'])
        ents = entities_dict.get(cocoid_str, [])
        acts = actions_dict.get(cocoid_str, "")
        
        samples = []
        for sentence in item['sentences']:
            # Lưu ý: lấy item['filename'] trực tiếp thay vì split nếu tên file đã chuẩn
            samples.append({'file_name': file_name, 'cocoid': cocoid_str, 'caps': caps, 'entities': ents, 'actions': acts, 'text': ' '.join(sentence['tokens'])})
        if item['split'] == 'train' or item['split'] == 'restval':
            data['train'] += samples
        elif item['split'] == 'val':
            data['val'] += samples
        elif item['split'] == 'test':
            data['val'] += samples # Use test set as validation set if needed, or create a separate test key
            # But the goal is to use it for evaluation. 
            # If we want a separate 'test' key, we need to handle it in train.py
            # Let's add it to data['test'] as planned
            if 'test' not in data:
                 data['test'] = []
            data['test'] += samples
    return data 

def load_data_for_inference(annot_path, caps_path=None, entities_path=None, actions_path=None):
    # SỬA LỖI: Thêm encoding='utf-8'
    annotations = json.load(open(annot_path, 'r', encoding='utf-8'))['images']
    if caps_path is not None:
        # SỬA LỖI: Thêm encoding='utf-8'
        retrieved_caps = json.load(open(caps_path, 'r', encoding='utf-8'))
        
    entities_dict = {}
    if entities_path and os.path.exists(entities_path):
        entities_dict = json.load(open(entities_path, 'r', encoding='utf-8'))
        
    actions_dict = {}
    if actions_path and os.path.exists(actions_path):
        actions_dict = json.load(open(actions_path, 'r', encoding='utf-8'))
        
    data = {'test': [], 'val': []}

    for item in annotations:
        file_name = item['filename']
        if caps_path is not None:
            caps = retrieved_caps[str(item['cocoid'])]
        else:
            caps = None
            
        cocoid_str = str(item['cocoid'])
        ents = entities_dict.get(cocoid_str, [])
        acts = actions_dict.get(cocoid_str, "")
        
        image = {'file_name': file_name, 'caps': caps, 'entities': ents, 'actions': acts, 'image_id': str(item['cocoid'])}
        if item['split'] == 'test':
            data['test'].append(image)
        elif item['split'] == 'val':
            data['val'].append(image)

    return data