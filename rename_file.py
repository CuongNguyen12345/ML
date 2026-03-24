import os

# Đường dẫn gốc đến thư mục chứa train, test, valid
# Bạn hãy thay đổi đường dẫn này cho đúng với máy của mình
root_path = r'E:\ML\Processed_Dataset'

folders_to_process = ['train', 'test', 'val']

for folder in folders_to_process:
    folder_path = os.path.join(root_path, folder)
    
    if not os.path.exists(folder_path):
        print(f"Không tìm thấy thư mục: {folder_path}")
        continue

    print(f"--- Đang xử lý tập: {folder} ---")

    # Lặp qua từng thư mục con (ví dụ: Aloe_Healthy, Spider_Plant_Leaf_Tip_Necrosis,...)
    for class_name in os.listdir(folder_path):
        class_path = os.path.join(folder_path, class_name)
        
        if os.path.isdir(class_path):
            files = [f for f in os.listdir(class_path) if os.path.isfile(os.path.join(class_path, f))]
            
            # Sắp xếp để đảm bảo thứ tự đánh số ổn định
            files.sort()
            
            count = 1
            for filename in files:
                # Lấy phần mở rộng của file (ví dụ: .jpg, .png)
                file_extension = os.path.splitext(filename)[1]
                
                # Tạo tên mới: TênThưMục_Số.jpg (ví dụ: Aloe_Healthy_1.jpg)
                new_name = f"{class_name}_{count}{file_extension}"
                
                old_file = os.path.join(class_path, filename)
                new_file = os.path.join(class_path, new_name)
                
                # Tránh trường hợp file đã có tên đúng rồi thì bỏ qua
                if old_file != new_file:
                    try:
                        os.rename(old_file, new_file)
                    except FileExistsError:
                        # Nếu trùng tên do quá trình chạy lại, có thể cộng thêm count
                        count += 1
                        new_name = f"{class_name}_{count}{file_extension}"
                        new_file = os.path.join(class_path, new_name)
                        os.rename(old_file, new_file)
                
                count += 1
            
            print(f"Đã đổi tên {count-1} file trong thư mục: {class_name}")

print("--- Hoàn tất! Tên file đã được làm sạch. ---")