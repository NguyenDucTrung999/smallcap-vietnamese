import os
import json
import torch
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO
from transformers import CLIPProcessor, CLIPModel

# ----------------- CONFIGURATION -----------------
DATASET_JSON = "smallcap/data/Newannotations/dataset_coco_vi.json"
IMAGE_BASE_DIR = "smallcap/data/images" # Thay đổi dựa theo thư mục chứa ảnh của bạn
OUTPUT_ENTITIES = "smallcap/data/Newannotations/yolo_entities.json"
OUTPUT_ACTIONS = "smallcap/data/Newannotations/action_labels.json"

YOLO_MODEL_NAME = "yolov8n.pt"  # Có thể dùng yolov10n.pt nếu hệ thống đã cài đặt
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

# Zero-shot action classes (Tiếng Việt & Tiếng Anh để CLIP nội suy)
ACTION_CLASSES_EN = [

    # Chuyển động & Tư thế cơ bản
    "standing", "sitting", "lying down", "walking", "running", "jumping", "crawling",

    # Tương tác & Biểu cảm
    "smiling", "crying", "talking", "looking", "hugging", "waving",

    # Sinh hoạt & Công việc
    "eating", "drinking", "sleeping", "reading", "writing", "working", "cooking",

    # Thao tác vật lý với đồ vật
    "holding", "pulling", "pushing", "throwing", "catching", "carrying", "taking photos",

    # Thể thao & Giải trí (Tối ưu cho UIT-ViIC / Flickr)
    "playing soccer", "kicking ball", "catching ball",   # Nhóm bóng đá
    "shooting basketball", "playing basketball",         # Nhóm bóng rổ
    "hitting with racket", "playing badminton", "playing tennis",  # Nhóm dùng vợt
    "cycling", "swimming", "surfing",                    # Thể thao ngoài trời
    "skateboarding", "climbing", "lifting weights",      # Thể thao mạo hiểm/thể hình
    "dancing", "singing", "flying kite"                  # Hoạt động giải trí
    ]
# Dịch để so sánh zero-shot CLIP
ACTION_CLASSES_VI = [
    # Chuyển động & Tư thế cơ bản
    "đứng", "ngồi", "nằm", "đi bộ", "chạy", "nhảy", "bò",

    # Tương tác & Biểu cảm
    "cười", "khóc", "nói", "nhìn", "ôm", "vẫy tay",

    # Sinh hoạt & Công việc
    "ăn", "uống", "ngủ", "đọc sách", "viết", "làm việc", "nấu ăn",

    # Thao tác vật lý với đồ vật
    "cầm", "kéo", "đẩy", "ném", "bắt", "mang", "chụp ảnh",

    # Thể thao & Giải trí (Tối ưu cho UIT-ViIC / Flickr)
    "đá bóng", "sút bóng", "bắt bóng",   # Nhóm bóng đá
    "ném rổ", "bóng rổ",                 # Nhóm bóng rổ
    "đánh vợt", "cầu lông", "tennis",    # Nhóm dùng vợt
    "đạp xe", "bơi lội", "lướt sóng",    # Thể thao ngoài trời
    "trượt ván", "leo núi", "tập tạ",    # Thể thao mạo hiểm/thể hình
    "nhảy múa", "ca hát", "thả diều"     # Hoạt động giải trí
]

# Bộ từ điển nhỏ chuyển nhãn COCO của YOLO sang Tiếng Việt (có thể bổ sung)
COCO_VI_MAP = {
    "person": "người", "bicycle": "xe đạp", "car": "ô tô", "motorcycle": "xe máy", 
    "airplane": "máy bay", "bus": "xe buýt", "train": "tàu hỏa", "truck": "xe tải", 
    "boat": "thuyền", "traffic light": "đèn giao thông", "fire hydrant": "vòi nước", 
    "stop sign": "biển báo dừng", "parking meter": "máy thu phí", "bench": "ghế đá", 
    "bird": "chim", "cat": "mèo", "dog": "chó", "horse": "ngựa", "sheep": "cừu", 
    "cow": "bò", "elephant": "voi", "bear": "gấu", "zebra": "ngựa vằn", "giraffe": "hươu cao cổ", 
    "backpack": "balo", "umbrella": "ô", "handbag": "túi xách", "tie": "cà vạt", "suitcase": "vali", 
    "frisbee": "đĩa ném", "skis": "ván trượt tuyết", "snowboard": "trượt tuyết", "sports ball": "bóng thể thao", 
    "kite": "diều", "baseball bat": "gậy bóng chày", "baseball glove": "găng tay bóng chày", "skateboard": "ván trượt", 
    "surfboard": "ván lướt sóng", "tennis racket": "vợt tennis", "bottle": "cái chai", "wine glass": "ly rượu", 
    "cup": "cốc", "fork": "dĩa", "knife": "dao", "spoon": "thìa", "bowl": "bát", "banana": "chuối", 
    "apple": "táo", "sandwich": "bánh mì", "orange": "cam", "broccoli": "súp lơ", "carrot": "cà rốt", 
    "hot dog": "hot dog", "pizza": "pizza", "donut": "bánh donut", "cake": "bánh ngọt", "chair": "ghế", 
    "couch": "sofa", "potted plant": "cây chậu", "bed": "giường", "dining table": "bàn ăn", 
    "toilet": "nhà vệ sinh", "tv": "tv", "laptop": "laptop", "mouse": "chuột máy tính", "remote": "điều khiển", 
    "keyboard": "bàn phím", "cell phone": "điện thoại di động", "microwave": "lò vi sóng", "oven": "lò nướng", 
    "toaster": "máy nướng bánh", "sink": "bồn rửa", "refrigerator": "tủ lạnh", "book": "sách", "clock": "đồng hồ", 
    "vase": "bình hoa", "scissors": "cái kéo", "teddy bear": "gấu bông", "hair drier": "máy sấy", "toothbrush": "bàn chải"
}

def main():
    print(">>> Khởi tạo các Mô hình AI...")
    yolo_model = YOLO(YOLO_MODEL_NAME)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(device)
    clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    
    print(f">>> Đang nạp danh sách ảnh từ: {DATASET_JSON}")
    if not os.path.exists(DATASET_JSON):
        print(f"Lỗi: Không tìm thấy file JSON: {DATASET_JSON}")
        return

    with open(DATASET_JSON, 'r', encoding='utf-8') as f:
        data = json.load(f)

    yolo_entities = {}
    action_labels = {}

    print(">>> Đang chạy trích xuất (YOLO + ActionCLIP zero-shot)...")
    for img_info in tqdm(data.get('images', [])):
        img_id = str(img_info['cocoid'])
        filename = img_info['filename']
        
        # Tìm đường dẫn thực tế (Thư mục con theo split)
        split_dir = "train2017" if img_info['split'] == "train" or img_info['split'] == 'restval' else f"{img_info['split']}2017"
        img_path = os.path.join(IMAGE_BASE_DIR, split_dir, filename)
        
        # Thử lại nếu ảnh nằm ngang hàng rễ (tuỳ dataset cấu trúc)
        if not os.path.exists(img_path):
            img_path = os.path.join(IMAGE_BASE_DIR, filename)

        if not os.path.exists(img_path):
            # Cảnh báo nhưng cứ vượt qua để tránh vỡ vòng lặp
            yolo_entities[img_id] = []
            action_labels[img_id] = ""
            continue

        try:
            image = Image.open(img_path).convert("RGB")
            
            # --- 1. YOLOv ENTITY EXTRACTION ---
            results = yolo_model(image, verbose=False)
            detected_classes = []
            if len(results) > 0:
                boxes = results[0].boxes
                if boxes is not None:
                    cls_indices = boxes.cls.cpu().numpy().astype(int)
                    for cls_id in cls_indices:
                        eng_label = yolo_model.names[cls_id]
                        vi_label = COCO_VI_MAP.get(eng_label, eng_label)
                        detected_classes.append(vi_label)
            
            # Lấy các thực thể duy nhất, tối đa 3-4 object
            unique_detected = list(set(detected_classes))[:4]
            yolo_entities[img_id] = unique_detected

            # --- 2. ACTION CLIP (ZERO-SHOT) ---
            # So khớp ảnh với list text actions
            inputs = clip_processor(text=ACTION_CLASSES_EN, images=image, return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                outputs = clip_model(**inputs)
                logits_per_image = outputs.logits_per_image
                probs = logits_per_image.softmax(dim=1)
                
            best_action_idx = probs.argmax().item()
            best_action_vi = ACTION_CLASSES_VI[best_action_idx]
            
            action_labels[img_id] = best_action_vi

        except Exception as e:
            print(f"Lỗi đọc ảnh {filename}: {e}")
            yolo_entities[img_id] = []
            action_labels[img_id] = ""

    # Lưu kết quả
    os.makedirs(os.path.dirname(OUTPUT_ENTITIES), exist_ok=True)
    with open(OUTPUT_ENTITIES, 'w', encoding='utf-8') as f:
        json.dump(yolo_entities, f, ensure_ascii=False, indent=2)

    with open(OUTPUT_ACTIONS, 'w', encoding='utf-8') as f:
        json.dump(action_labels, f, ensure_ascii=False, indent=2)

    print(f"\n>>> HOÀN TẤT. Kết quả lưu tại:\n- {OUTPUT_ENTITIES}\n- {OUTPUT_ACTIONS}")

if __name__ == "__main__":
    main()
