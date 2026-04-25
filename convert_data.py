import json
import os
from underthesea import word_tokenize

def convert_to_karpathy_merged(train_path, val_path, test_path, output_path):
    karpathy_data = {"images": []}
    
    splits = [
        (train_path, 'train'),
        (val_path, 'val'),
        (test_path, 'test')
    ]

    for path, split_name in splits:
        if not os.path.exists(path):
            print(f"Warning: File not found: {path}")
            continue

        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Bước 1: Gom nhóm các caption theo image_id
        id_to_sentences = {}
        for ann in data['annotations']:
            img_id = ann['image_id']
            if img_id not in id_to_sentences:
                id_to_sentences[img_id] = []
            
            # Cấu trúc 'sentences' mà hàm load_data_for_training yêu cầu
            id_to_sentences[img_id].append({
                "tokens": word_tokenize(ann['caption'], format="text").lower().split(),
                "raw": ann['caption']
            })
        
        # Bước 2: Thêm vào cấu trúc chung
        for img in data['images']:
            img_id = img['id']
            if img_id in id_to_sentences:
                karpathy_data["images"].append({
                    "cocoid": img_id,
                    "filename": img['file_name'],
                    "split": split_name,
                    "sentences": id_to_sentences[img_id]
                })

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(karpathy_data, f, ensure_ascii=False)
    print(f"Đã chuyển đổi và gộp xong: {output_path}")

# Đường dẫn file gốc
base_dir = r'd:/Project_github/SmallCap/DataPreprocessing/UIT-ViIC-20200417T021508Z-001/UIT-ViIC'
train_path = os.path.join(base_dir, 'uitviic_captions_train2017.json')
val_path = os.path.join(base_dir, 'uitviic_captions_val2017.json')
test_path = os.path.join(base_dir, 'uitviic_captions_test2017.json')

# Đường dẫn file đích
output_path = r'd:/Project_github/SmallCap/smallcap/data/Newannotations/dataset_coco_vi.json'

# Tạo thư mục nếu chưa có
os.makedirs(os.path.dirname(output_path), exist_ok=True)

# Chạy lệnh chuyển đổi
convert_to_karpathy_merged(train_path, val_path, test_path, output_path)