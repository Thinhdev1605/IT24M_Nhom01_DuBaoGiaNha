# 🏡 DT01: Dự Báo Giá Nhà Hà Nội & Giải Thích Yếu Tố Ảnh Hưởng

Đồ án cuối kỳ môn **Học máy (Machine Learning)** — Lớp **IT24M** (Nhóm **XX**).  
Dự án xây dựng mô hình hồi quy dự đoán giá nhà tại Hà Nội từ dữ liệu thực tế, giải thích các yếu tố tác động đến giá bán (Feature Importance) và đóng gói thành ứng dụng Web Demo bằng Streamlit.

---

## 👥 Thành viên & Phân công vai trò

| Vai trò | Họ và tên | MSSV | Nhiệm vụ chính | Tệp tin phụ trách |
| :--- | :--- | :--- | :--- | :--- |
| **SV1 (Data & Leader)** | [Kpa Trần Quang Thịnh] | [110431] | Quản lý Repo/tiến độ, thu thập & làm sạch dữ liệu, lọc Outliers, Feature Engineering, EDA | `data/`, `notebooks/01_eda_preprocessing.ipynb` |
| **SV2 (Modeling & Eval)** | [Lê Duy Tài] | [109443] | Xây dựng Pipeline chuẩn (`ColumnTransformer`), huấn luyện & so sánh $\ge 4$ mô hình, tinh chỉnh `GridSearchCV`, xuất `.joblib` | `notebooks/02_modeling_evaluation.ipynb`, `src/train.py`, `models/` |
| **SV3 (App UI & Docs)** | Đặng Quốc Nam] | [110065] | Xây dựng Web Demo Streamlit, kiểm thử ca biên, hoàn thiện Báo cáo & Slide | `app.py`, `requirements.txt`, `README.md`, `report/` |

---

## 📂 Cấu trúc Repository

```text
IT24M_NhomXX_DuBaoGiaNha/
├── data/            # Dữ liệu sạch (clean_housing_hanoi.csv) & hướng dẫn tải dữ liệu gốc
├── notebooks/       # 01_eda_preprocessing.ipynb & 02_modeling_evaluation.ipynb
├── models/          # File Pipeline + mô hình tốt nhất (.joblib)
├── src/train.py     # Script huấn luyện độc lập tái lập kết quả
├── report/          # BaoCao_NhomXX.pdf & Slide_NhomXX.pdf
├── app.py           # Ứng dụng Web Demo Streamlit
├── requirements.txt # Danh sách thư viện Python cần thiết
└── README.md        # Tài liệu giới thiệu dự án & hướng dẫn chạy
