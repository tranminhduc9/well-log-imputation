# Khôi phục dữ liệu well log với Conv-SAITS

Dự án nghiên cứu cách khôi phục các giá trị bị thiếu trên bốn đường log **GR, RHOB, NPHI và DTC** của bộ dữ liệu GeoLink. [Conv-SAITS](src/models/conv_saits/) kết hợp tích chập đa tỉ lệ theo chiều sâu với hai khối self-attention của SAITS để khai thác cả thông tin lân cận và mối quan hệ giữa các đường log.

## Thiết kế thực nghiệm

Dữ liệu được chia **theo giếng** với tỉ lệ mặc định 70% huấn luyện, 15% xác thực và 15% kiểm thử. Ngưỡng lọc ngoại lệ (phân vị 1% và 99%) và các tham số chuẩn hóa Z-score đều được tính trên tập huấn luyện.

Các khoảng có đủ dữ liệu được chia thành những cửa sổ không chồng lấn, mỗi cửa sổ gồm **256 điểm chiều sâu × 4 đường log**. Khi đánh giá, mỗi cửa sổ có một đường log được chọn ngẫu nhiên để che dữ liệu.

| Kịch bản | Phần dữ liệu bị che trên đường log đã chọn |
| --- | --- |
| Single | Một điểm |
| Block-20 | 20 điểm liên tiếp |
| Block-100 | 100 điểm liên tiếp |
| Entire-Log | Toàn bộ 256 điểm trong cửa sổ |

Notebook huấn luyện so sánh **Conv-SAITS** với **nội suy tuyến tính, XGBoost, SAITS và FlexLogNet** trên ba seed `912`, `219` và `129`. [Mã nguồn](src/experiments/registry.py) cũng hỗ trợ LOCF và BRITS ngoài danh sách mặc định.

Các mô hình dùng chung vị trí che cho từng seed và kịch bản. Với mạng nơ-ron, checkpoint được chọn theo RMSE trung bình của bốn kịch bản trên tập xác thực. **RMSE và MAE** chỉ tính tại các vị trí bị che. Báo cáo tổng thể dùng dữ liệu chuẩn hóa, còn báo cáo từng đường log dùng đơn vị đo gốc.

## Cách chạy

### 1. Cài đặt và tiền xử lý

Đặt các tệp `.las` trực tiếp trong `data/raw/` rồi chạy từ thư mục gốc của dự án. Dữ liệu, checkpoint và kết quả thực nghiệm không được lưu trong Git.

```bash
python -m pip install -r requirements.txt
python -m src.preprocessing.run_preprocessing
```

Lệnh tiền xử lý tạo `data/processed/preprocessing_parameters.json` và ba thư mục `train/`, `val/`, `test/`. Mỗi thư mục chứa `segments.npy` và `metadata.csv`. Hai tập `val/` và `test/` có thêm các tệp `mask_*.npy` cho bốn kịch bản.

### 2. Chạy thực nghiệm

Nếu dùng cấu hình có sẵn trong `MODEL_SETTINGS`, bạn có thể bắt đầu ngay với [train_models.ipynb](notebook/train_models.ipynb).

| Notebook | Mục đích | Đầu ra mặc định |
| --- | --- | --- |
| [finetune_hyper.ipynb](notebook/finetune_hyper.ipynb) | Tìm siêu tham số theo RMSE trên tập xác thực | `/kaggle/working/well-log-tuning/best_model_settings.json` |
| [train_models.ipynb](notebook/train_models.ipynb) | Huấn luyện, đánh giá và lưu checkpoint theo mô hình và seed | `/kaggle/working/models/` |
| [ablation.ipynb](notebook/ablation.ipynb) | So sánh sáu cấu hình A0–A5 để đánh giá vai trò của tích chập đa tỉ lệ, trộn kênh và trộn biến | `/kaggle/working/ablation-results/summary.csv` |

Ba notebook trên mặc định chạy trên Kaggle với `DEVICE = "cuda"`. Đặt `DATA_ROOT` trỏ đến thư mục chứa trực tiếp `preprocessing_parameters.json`, `train/`, `val/` và `test/`.

Để chạy `train_models.ipynb` trên máy cá nhân, bỏ qua ô clone và `%cd` của Kaggle. Mở notebook từ thư mục gốc hoặc `notebook/`, rồi thay các biến đường dẫn và thiết bị trong ô cấu hình. Giữ nguyên biến `MODELS`.

```python
PROJECT_ROOT = Path.cwd()
if PROJECT_ROOT.name == "notebook":
    PROJECT_ROOT = PROJECT_ROOT.parent
DATA_ROOT = PROJECT_ROOT / "data" / "processed"
OUTPUT_ROOT = PROJECT_ROOT / "results" / "models"
DEVICE = "cpu"  # Đổi thành "cuda" nếu dùng GPU có hỗ trợ CUDA.
```
