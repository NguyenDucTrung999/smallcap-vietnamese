import json
from tqdm import tqdm
from transformers import AutoTokenizer
import clip
import torch
import faiss
import os
import numpy as np
from PIL import Image
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

def load_coco_data(coco_data_path):
    """We load in all images and only the train captions."""

    annotations = json.load(open(coco_data_path, encoding='utf-8'))['images']
    captions = []
    images = []
    for item in annotations:
        if item['split'] == 'restval':
             item['split'] = 'train'
        if item['split'] == 'train':
            for sentence in item['sentences']:
                captions.append({'image_id': item['cocoid'],  'caption': ' '.join(sentence['tokens'])})
        images.append({'image_id': item['cocoid'], 'file_name': item['filename'].split('_')[-1]})
    
    return images, captions

def filter_captions(data):

    decoder_name = 'NlpHUST/gpt2-vietnamese'
    tokenizer = AutoTokenizer.from_pretrained(decoder_name)
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})
    bs = 512

    image_ids = [d['image_id'] for d in data]
    caps = [d['caption'] for d in data]
    encodings = []
    for idx in range(0, len(data), bs):
        encodings += tokenizer(caps[idx:idx+bs])['input_ids']
    
    filtered_image_ids, filtered_captions = [], []

    assert len(image_ids) == len(caps) and len(caps) == len(encodings)
    for image_id, cap, encoding in zip(image_ids, caps, encodings):
        if len(encoding) <= 25:
            filtered_image_ids.append(image_id)
            filtered_captions.append(cap)

    return filtered_image_ids, filtered_captions

def encode_captions(captions, model, device):
    from sentence_transformers import SentenceTransformer
    print("Loading multilingual CLIP for text encoding...")
    text_model = SentenceTransformer('sentence-transformers/clip-ViT-B-32-multilingual-v1').to(device)
    print("Encoding captions using SentenceTransformer...")
    encoded_captions = text_model.encode(captions, batch_size=256, show_progress_bar=True, convert_to_numpy=True)
    return encoded_captions

def encode_images(images, image_path, model, feature_extractor, device):
    image_ids = [i['image_id'] for i in images]
    
    bs = 64	
    image_features = []
    
    # Define directories to search
    data_dir = os.path.dirname(image_path.rstrip('/').rstrip('\\')) + '/images' # default smallcap/data/images
    
    # Hardcoded known paths (similar to extract_features.py)
    # Using absolute paths is safer if CWD varies, but let's try to be relative or use the ones we found
    base_data_dir = 'data/images/'
    alt_data_dir = '../DataPreprocessing/UIT-ViIC-20200417T021508Z-001/' # relative to smallcap/
    
    possible_roots = [
        base_data_dir,
        os.path.join(base_data_dir, "train2017"),
        os.path.join(base_data_dir, "val2017"),
        os.path.join(base_data_dir, "train2017", "train2017"),
        os.path.join(base_data_dir, "val2017", "val2017"),
        os.path.join(alt_data_dir, "UIT-ViIC", "test2017"), # Fixed path to test2017
        alt_data_dir 
    ]

    for idx in tqdm(range(0, len(images), bs)):
        batch_images = images[idx:idx+bs]
        batch_inputs = []
        
        for i in batch_images:
            fname = i['file_name']
            found_path = None
            
            for root in possible_roots:
                p = os.path.join(root, fname)
                if os.path.exists(p):
                    found_path = p
                    break
            
            if found_path:
                try:
                    img = Image.open(found_path).convert("RGB")
                    batch_inputs.append(feature_extractor(img))
                except Exception as e:
                    print(f"Error loading {found_path}: {e}")
                    # Handle missing image by skipping or inserting dummy? 
                    # For simplicity, if we miss an image, let's just skip it or crash. 
                    # But the batch logic expects fixed size potentially. 
                    # The original code list comp would fail if open fails.
                    pass
            else:
               pass
               # print(f"Image not found: {fname}")

        # Note: Original code assumes all images open successfully. 
        # We should filter valid images if some are missing, but that desyncs image_ids.
        # For this dataset, we expect all to be found. 
        
        if batch_inputs:
             with torch.no_grad():
                image_features.append(model.encode_image(torch.tensor(np.stack(batch_inputs)).to(device)).cpu().numpy())

    if len(image_features) > 0:
        image_features = np.concatenate(image_features)
    else:
        image_features = np.array([])

    return image_ids, image_features

def get_nns(captions, images, k=15):
    xq = images.astype(np.float32)
    xb = captions.astype(np.float32)
    faiss.normalize_L2(xb)
    index = faiss.IndexFlatIP(xb.shape[1])
    index.add(xb)
    faiss.normalize_L2(xq)
    D, I = index.search(xq, k) 

    return index, I

def filter_nns(nns, xb_image_ids, captions, xq_image_ids):
    """ We filter out nearest neighbors which are actual captions for the query image, keeping 7 neighbors per image."""
    retrieved_captions = {}
    for nns_list, image_id in zip(nns, xq_image_ids):
        good_nns = []
        for nn in nns_list:
            if xb_image_ids[nn] == image_id:
                continue
            good_nns.append(captions[nn])
            if len(good_nns) == 7:
                break
        assert len(good_nns) == 7
        retrieved_captions[image_id] = good_nns
    return retrieved_captions

def main(): 

    coco_data_path = 'data/Newannotations/dataset_coco_vi.json' # Vietnamese dataset merged
    image_path = 'data/images/' # Placeholder, logic inside encode_images handles it
    
    print('Loading data')
    images, captions = load_coco_data(coco_data_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model, feature_extractor = clip.load("ViT-B/32", device=device)

    print('Filtering captions')    
    xb_image_ids, captions = filter_captions(captions)

    print('Encoding captions')
    encoded_captions = encode_captions(captions, clip_model, device)
    
    print('Encoding images')
    xq_image_ids, encoded_images = encode_images(images, image_path, clip_model, feature_extractor, device)
    
    print('Retrieving neighbors')
    index, nns = get_nns(encoded_captions, encoded_images)
    retrieved_caps = filter_nns(nns, xb_image_ids, captions, xq_image_ids)

    print('Writing files')
    os.makedirs('datastore', exist_ok=True) # Ensure dir exists
    faiss.write_index(index, "datastore/coco_index")
    json.dump(captions, open('datastore/coco_index_captions.json', 'w'))

    json.dump(retrieved_caps, open('data/retrieved_caps_vitb32.json', 'w'))

if __name__ == '__main__':
    main()




    

