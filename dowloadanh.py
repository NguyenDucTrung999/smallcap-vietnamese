import os
import urllib.request

# Đường dẫn thư mục bạn yêu cầu
folder_path = r"C:/Users/Admin/Pictures/testdemo/"

# Kiểm tra và tự động tạo thư mục nếu nó chưa tồn tại
if not os.path.exists(folder_path):
    os.makedirs(folder_path)
    print(f"Đã tạo thư mục mới: {folder_path}")

# Danh sách tên file và link ảnh thực tế (chất lượng cao)
images = {
    # 8 Ảnh thể thao thực tế
    "the_thao_1.jpg": "https://images.unsplash.com/photo-1579952363873-27f3bade9f55?q=80&w=1000&auto=format&fit=crop", # Bóng đá
    "the_thao_2.jpg": "https://images.unsplash.com/photo-1546519638-68e109498ffc?q=80&w=1000&auto=format&fit=crop", # Bóng rổ
    "the_thao_3.jpg": "https://images.unsplash.com/photo-1595435934249-5df7ed86e1c0?q=80&w=1000&auto=format&fit=crop", # Quần vợt
    "the_thao_4.jpg": "https://images.unsplash.com/photo-1611162616475-46b635cb6868?q=80&w=1000&auto=format&fit=crop", # Điền kinh
    "the_thao_5.jpg": "https://images.unsplash.com/photo-1530549387789-4c1017266635?q=80&w=1000&auto=format&fit=crop", # Bơi lội
    "the_thao_6.jpg": "https://images.unsplash.com/photo-1612872087720-bb876e2e67d1?q=80&w=1000&auto=format&fit=crop", # Bóng chuyền
    "the_thao_7.jpg": "https://images.unsplash.com/photo-1552674605-db6ffd4facb5?q=80&w=1000&auto=format&fit=crop", # Chạy bộ/Marathon
    "the_thao_8.jpg": "https://images.unsplash.com/photo-1526676037777-05a232554f77?q=80&w=1000&auto=format&fit=crop", # Gym/Thể hình
    
    # 2 Ảnh đường phố, xe cộ thực tế
    "xe_co_1.jpg": "https://images.unsplash.com/photo-1449844908441-8829872d2607?q=80&w=1000&auto=format&fit=crop", # Giao thông ngã tư
    "xe_co_2.jpg": "https://images.unsplash.com/photo-1515162816999-a0c47dc192f7?q=80&w=1000&auto=format&fit=crop"  # Người qua đường và xe cộ
}

print("Bắt đầu tiến trình tải ảnh thực tế...\n" + "-"*30)

# Chạy vòng lặp để tải từng ảnh
for filename, url in images.items():
    save_path = os.path.join(folder_path, filename)
    
    try:
        print(f"Đang tải: {filename}...")
        # Thêm header User-Agent để tải thành công từ Unsplash
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
        with urllib.request.urlopen(req) as response, open(save_path, 'wb') as out_file:
            out_file.write(response.read())
        print(" => Thành công!")
    except Exception as e:
        print(f" => Lỗi khi tải {filename}: {e}")

print("-" * 30)
print(f"Hoàn tất! Hãy mở thư mục {folder_path} để kiểm tra bộ ảnh mới.")