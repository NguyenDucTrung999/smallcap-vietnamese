import os
import json
import pandas as pd
from tqdm import tqdm 
from PIL import Image
import torch
import h5py
from transformers import logging, CLIPImageProcessor, CLIPVisionModel

logging.set_verbosity_error()

# --- CẤU HÌNH ---
data_dir = 'D:/Project_github/SmallCap/smallcap/data/images/' 
# Additional source for images (where test2017 is located)
alt_data_dir = 'D:/Project_github/SmallCap/DataPreprocessing/UIT-ViIC-20200417T021508Z-001/'
features_dir = 'features/'
if not os.path.exists(features_dir):
    os.makedirs(features_dir)

# File JSON đã convert (Merged)
merged_json_path = 'D:/Project_github/SmallCap/smallcap/data/Newannotations/dataset_coco_vi.json'

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

encoder_name = 'openai/clip-vit-base-patch32'
feature_extractor = CLIPImageProcessor.from_pretrained(encoder_name) 
clip_encoder = CLIPVisionModel.from_pretrained(encoder_name).to(device)

def process_one_split(json_path, split_name):
    print(f"\n--- Đang xử lý tập {split_name} ---")
    if not os.path.exists(json_path):
        print(f"Bỏ qua: Không tìm thấy {json_path}")
        return

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        annotations = data['images']

    # Filter by split if using merged file
    annotations = [item for item in annotations if item['split'] == split_name]

    if not annotations:
        print(f"Không tìm thấy dữ liệu cho split '{split_name}'. Kiểm tra lại file JSON.")
        return

    # Tạo DataFrame
    data_list = [{'file_name': item['filename'], 'cocoid': item['cocoid']} for item in annotations]
    df = pd.DataFrame(data_list)
    bs = 128 
    
    output_file = os.path.join(features_dir, f'{split_name}.hdf5')
    h5py_file = h5py.File(output_file, 'w')
    
    count_success = 0 
    
    # Pre-calculate paths to avoid repeated joins in loop if possible, or just keep it simple
    
    for idx in tqdm(range(0, len(df), bs), desc=f"Encoding {split_name}"):
        batch_df = df[idx:idx + bs]
        cocoids = batch_df['cocoid'].tolist()
        file_names = batch_df['file_name'].tolist()
        
        images = []
        valid_cocoids = []
        
        for cocoid, f_name in zip(cocoids, file_names):
            # --- TỰ ĐỘNG TÌM ĐƯỜNG DẪN ĐÚNG ---
            possible_paths = [
                os.path.join(data_dir, f_name),
                os.path.join(data_dir, "train2017", f_name),
                os.path.join(data_dir, "val2017", f_name),
                os.path.join(data_dir, "train2017", "train2017", f_name), 
                os.path.join(data_dir, "val2017", "val2017", f_name), # Cho tập Val bị lồng
                os.path.join(alt_data_dir, "test2017", f_name), # Check test2017 in alt dir
                os.path.join(alt_data_dir, f_name)
            ]
            
            img_path = None
            for p in possible_paths:
                if os.path.exists(p):
                    img_path = p
                    break
            
            if img_path:
                try:
                    images.append(Image.open(img_path).convert("RGB"))
                    valid_cocoids.append(cocoid)
                    count_success += 1
                except:
                    pass
            # else:
            #     print(f"Warning: Image not found {f_name}")

        if not images: continue

        with torch.no_grad(): 
            pixel_values = feature_extractor(images, return_tensors='pt').pixel_values.to(device)
            encodings = clip_encoder(pixel_values=pixel_values).last_hidden_state.cpu().numpy() 

        for cocoid, encoding in zip(valid_cocoids, encodings):
            h5py_file.create_dataset(str(cocoid), (50, 768), data=encoding)
            
    h5py_file.close()
    print(f"-> Hoàn tất {split_name}. Thành công: {count_success}/{len(df)} ảnh.")

# Chạy tạo features cho tập TEST (hoặc các tập khác nếu cần)
# process_one_split(merged_json_path, 'train')
# process_one_split(merged_json_path, 'val')
process_one_split(merged_json_path, 'test')