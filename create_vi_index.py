import os
import json
import h5py
import numpy as np
import faiss
from tqdm import tqdm

# --- CẤU HÌNH ĐƯỜNG DẪN ---
# File feature tập train vừa tạo
features_path = 'features/train.hdf5' 

# File JSON train đã convert (để lấy nội dung caption)
train_json_path = 'D:/Project_github/SmallCap/smallcap/data/Newannotations/dataset_coco_vi_train.json'

# Thư mục lưu kết quả
datastore_dir = 'datastore'
if not os.path.exists(datastore_dir):
    os.makedirs(datastore_dir)

output_index_path = os.path.join(datastore_dir, 'vi_index')
output_caps_path  = os.path.join(datastore_dir, 'vi_index_captions.json')
# ---------------------------

print(">>> BẮT ĐẦU TẠO DATASTORE CHO TIẾNG VIỆT...")

# 1. Đọc dữ liệu từ file HDF5
print(f"1. Đang đọc features từ {features_path}...")
features_list = []
ids_list = []

with h5py.File(features_path, 'r') as f:
    # Lấy danh sách ID và sắp xếp để đảm bảo thứ tự
    # Lưu ý: Các key trong hdf5 là string, cần sort để khớp với thứ tự add vào FAISS
    keys = sorted(list(f.keys()), key=lambda x: int(x))
    
    for k in tqdm(keys, desc="Loading vectors"):
        # f[k] có shape (50, 768). 
        # Token đầu tiên [0] thường là global feature của ảnh trong CLIP
        vec = f[k][0] 
        features_list.append(vec)
        ids_list.append(k)

# Chuyển sang numpy array
features = np.array(features_list).astype('float32')
print(f"   -> Đã load {features.shape[0]} vector. Kích thước: {features.shape}")

# 2. Xây dựng FAISS Index
print("2. Đang xây dựng FAISS Index...")
# Sử dụng L2 distance (khoảng cách Ơ-clit) phù hợp cho việc tìm kiếm
d = 768 # Kích thước vector CLIP ViT-B/32
index = faiss.IndexFlatL2(d)
index.add(features)

# Lưu file index xuống ổ cứng
faiss.write_index(index, output_index_path)
print(f"   -> Đã lưu Index tại: {output_index_path}")

# 3. Tạo file Mapping Caption (Dùng để model tra cứu)
print("3. Đang tạo file mapping Captions...")
vi_captions_dict = {}

with open(train_json_path, 'r', encoding='utf-8') as f:
    train_data = json.load(f)
    
    # Tạo dictionary mapping: image_id -> list of captions
    # Cần duyệt qua để map đúng cocoid với caption
    temp_dict = {}
    for item in train_data['images']:
        str_id = str(item['cocoid'])
        # Lấy danh sách các câu caption dạng text (raw)
        caps = [sent['raw'] for sent in item['sentences']]
        temp_dict[str_id] = caps

    # Sắp xếp lại theo đúng thứ tự của ids_list đã add vào FAISS (quan trọng!)
    # FAISS truy xuất theo index (0, 1, 2...), nên ta cần map index đó về caption
    # Tuy nhiên, SmallCap thường map theo ID ảnh. 
    # Ta sẽ lưu dict key là image_id để file train.py tra cứu.
    vi_captions_dict = temp_dict

with open(output_caps_path, 'w', encoding='utf-8') as f:
    json.dump(vi_captions_dict, f, ensure_ascii=False)

print(f"   -> Đã lưu Captions tại: {output_caps_path}")
print("\n>>> HOÀN THÀNH! BẠN ĐÃ SẴN SÀNG TRAIN.")