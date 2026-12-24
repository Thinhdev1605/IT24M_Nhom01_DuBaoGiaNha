# 🏡 DT01: Dự Báo Giá Nhà Hà Nội & Giải Thích Yếu Tố Ảnh Hưởng

Đồ án cuối kỳ môn **Học máy (Machine Learning)** — Lớp **IT24M** (**Nhóm 01**).  
Dự án xây dựng mô hình hồi quy dự đoán giá nhà tại Hà Nội từ dữ liệu thực tế, giải thích các yếu tố tác động đến giá bán (Feature Importance) và đóng gói thành ứng dụng Web Demo bằng Streamlit.

---

## 👥 Thành viên & Phân công vai trò

| Vai trò | Họ và tên | MSSV | Nhiệm vụ chính | Tệp tin phụ trách |
| :--- | :--- | :--- | :--- | :--- |
| **SV1 (Data & Leader)** | Kpa Trần Quang Thịnh | 110431 | Quản lý Repo/tiến độ, thu thập & làm sạch dữ liệu, lọc Outliers, Feature Engineering, EDA | `data/`, `notebooks/01_eda_preprocessing.ipynb` |
| **SV2 (Modeling & Eval)** | Lê Duy Tài | 109443 | Xây dựng Pipeline chuẩn (`ColumnTransformer`), huấn luyện & so sánh ≥ 4 mô hình, tinh chỉnh `GridSearchCV`, xuất `.joblib` | `notebooks/02_modeling_evaluation.ipynb`, `src/train.py`, `models/` |
| **SV3 (App UI & Docs)** | Đặng Quốc Nam | 110065 | Xây dựng Web Demo Streamlit, kiểm thử ca biên, hoàn thiện Báo cáo & Slide | `app.py`, `requirements.txt`, `README.md`, `report/` |

---

## 📂 Cấu trúc Repository

```text
IT24M_Nhom01_DuBaoGiaNha/
├── data/            # Dữ liệu sạch (clean_housing_hanoi.csv) & hướng dẫn tải dữ liệu gốc
├── notebooks/       # 01_eda_preprocessing.ipynb & 02_modeling_evaluation.ipynb
├── models/          # File Pipeline + mô hình tốt nhất (.joblib)
├── src/train.py     # Script huấn luyện độc lập tái lập kết quả
├── report/          # BaoCao_Nhom01.pdf & Slide_Nhom01.pdf
├── app.py           # Ứng dụng Web Demo Streamlit
├── requirements.txt # Danh sách thư viện Python cần thiết
└── README.md        # Tài liệu giới thiệu dự án & hướng dẫn chạy
```

---

## 📊 Dữ liệu & Tiền xử lý (SV1)

* **Nguồn dữ liệu:** *Vietnam Housing Dataset (Hanoi)* trên Kaggle (`VN_housing_dataset.csv`, 82.497 dòng thô, 13 cột).
* **Các bước làm sạch đã thực hiện:**
  1. Xóa 815 bản ghi trùng lặp hoàn toàn và 14 dòng thiếu nhãn mục tiêu/diện tích/quận.
  2. Tách chuỗi đơn vị tiếng Việt (`m²`, `phòng`, `tầng`, `triệu/m²`, `tỷ/m²`, `đ/m²`) sang dạng số chuẩn và tính tổng giá nhà `gia_ty = (dien_tich * don_gia_trieu_m2) / 1000`.
  3. Lọc giá ảo và ngoại lai (Outliers) bằng ngưỡng phân vị **1%–99%** cho diện tích, đơn giá và tổng giá nhà → giữ lại **76.908 dòng sạch** (diện tích 19–170 m², giá 1,30–20,50 tỷ VNĐ).
  4. Tạo đặc trưng mới (Feature Engineering): `dien_tich_su_dung = dien_tich * so_tang` (tăng tương quan tuyến tính với giá nhà từ 0,61 lên 0,67).
  5. Giữ nguyên `NaN` ở các biến đầu vào (`X`), giữ dạng chuỗi cho biến phân loại và chưa chuẩn hóa thang đo để SV2 xử lý trong `ColumnTransformer` + `Pipeline` (tránh Data Leakage).

---

## 🤖 Kết quả so sánh mô hình (SV2 cập nhật ở Tuần 2)

Đánh giá công bằng trên cùng tập Test (**15.382 căn nhà**, chia 80/20 với `random_state=42` trước khi tiền xử lý, loại bỏ hoàn toàn `don_gia_trieu_m2`):

| Nhóm thuật toán | Mô hình | RMSE (tỷ VNĐ) | MAE (tỷ VNĐ) | R² |
| :--- | :--- | :---: | :---: | :---: |
| **Hiện đại (CLO3)** | **Gradient Boosting Regressor** *(Tốt nhất)* | **1.6961** | **1.0532** | **0.6073** |
| Hiện đại (CLO3) | Random Forest (GridSearchCV) | 1.7136 | 1.0524 | 0.5992 |
| Kinh điển (CLO2) | Decision Tree Regressor | 1.8115 | 1.1036 | 0.5521 |
| Kinh điển (CLO2) | Ridge Regression | 1.8257 | 1.1682 | 0.5451 |
| Kinh điển (CLO2) | Linear Regression | 1.8258 | 1.1684 | 0.5450 |

* **Mô hình được đóng gói (`models/best_pipeline.joblib`, ~0.19 MB):** `Pipeline` gồm `ColumnTransformer` + `GradientBoostingRegressor(n_estimators=150, max_depth=5, random_state=42)`.
* **Tham số tối ưu của Random Forest (`GridSearchCV`, `cv=3`):** `n_estimators=150`, `max_depth=15`, `min_samples_leaf=5` (`R²` CV trung bình = `0.5974`).
* **Thông số bàn giao cho SV3 (Web Streamlit):** Dùng `MAE = 1.0532` tỷ VNĐ để hiển thị khoảng giá dự báo $\hat{y} \pm 1.0532$ tỷ VNĐ; chỉ cần gọi trực tiếp `pipeline.predict(df)` với 8 cột đầu vào (`quan`, `loai_hinh`, `phap_ly`, `dien_tich`, `so_tang`, `so_phong_ngu`, `mat_tien`, `dien_tich_su_dung`).

---

## 🚀 Hướng dẫn cài đặt và chạy Web Demo (SV3 cập nhật ở Tuần 3)

```bash
# 1. Clone dự án về máy
git clone https://github.com/Thinhdev1605/IT24M_Nhom01_DuBaoGiaNha.git
cd IT24M_Nhom01_DuBaoGiaNha

# 2. Cài đặt các thư viện cần thiết
pip install -r requirements.txt

# 3. Chạy ứng dụng Streamlit
streamlit run app.py
```

### 📷 Ảnh chụp màn hình Demo
<img width="1912" height="906" alt="image" src="https://github.com/user-attachments/assets/f718ab48-0f93-4842-a87d-b6303b5e6f16" />

<img width="1899" height="933" alt="image" src="https://github.com/user-attachments/assets/f0638e65-6c1c-4fb1-9be9-7141b6768275" />

