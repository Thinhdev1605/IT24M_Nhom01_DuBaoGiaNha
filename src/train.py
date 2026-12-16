"""
Script huấn luyện và đánh giá mô hình dự báo giá nhà Hà Nội (Tuần 2 - SV2).
Chạy độc lập từ thư mục gốc dự án:
    python src/train.py
"""

import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score


def build_preprocessor(num_features: list[str], cat_features: list[str]) -> ColumnTransformer:
    """Dựng ColumnTransformer chuẩn tránh Data Leakage."""
    num_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    cat_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(transformers=[
        ("num", num_transformer, num_features),
        ("cat", cat_transformer, cat_features),
    ])


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "clean_housing_hanoi.csv"
    model_dir = project_root / "models"
    model_path = model_dir / "best_pipeline.joblib"

    # 1. Đọc dữ liệu sạch từ SV1
    df = pd.read_csv(data_path)
    print(f"Đã đọc dữ liệu: {df.shape[0]:,} dòng, {df.shape[1]} cột từ {data_path}")

    # 8 cột đầu vào chuẩn (tuyệt đối loại bỏ don_gia_trieu_m2 để tránh Target Leakage)
    num_features = [
        "dien_tich",
        "so_tang",
        "so_phong_ngu",
        "mat_tien",
        "dien_tich_su_dung",
    ]
    cat_features = ["quan", "loai_hinh", "phap_ly"]
    feature_cols = cat_features + num_features

    assert "don_gia_trieu_m2" not in feature_cols, "Lỗi Target Leakage: không được đưa don_gia_trieu_m2 vào X!"

    X = df[feature_cols].copy()
    y = df["gia_ty"].copy()

    # Chia Train/Test trước mọi bước biến đổi để chống Data Leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Kích thước tập Train: {X_train.shape[0]:,} | Tập Test: {X_test.shape[0]:,}")

    # 2. Huấn luyện & so sánh các mô hình Kinh điển (CLO2) vs Hiện đại (CLO3)
    models = {
        "Linear Regression": ("Kinh điển (CLO2)", LinearRegression()),
        "Ridge Regression": ("Kinh điển (CLO2)", Ridge(alpha=1.0)),
        "Decision Tree Regressor": (
            "Kinh điển (CLO2)",
            DecisionTreeRegressor(max_depth=12, min_samples_leaf=5, random_state=42),
        ),
        "Gradient Boosting Regressor": (
            "Hiện đại (CLO3)",
            GradientBoostingRegressor(n_estimators=150, max_depth=5, random_state=42),
        ),
    }

    results = []
    fitted_pipelines = {}

    for name, (group, reg) in models.items():
        print(f"Đang huấn luyện: {name}...")
        preprocessor = build_preprocessor(num_features, cat_features)
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", reg)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        rmse = float(root_mean_squared_error(y_test, preds))
        mae = float(mean_absolute_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))

        results.append({
            "Nhóm thuật toán": group,
            "Mô hình": name,
            "RMSE": round(rmse, 4),
            "MAE": round(mae, 4),
            "R2": round(r2, 4),
        })
        fitted_pipelines[name] = pipe

    # 3. Tinh chỉnh Random Forest bằng GridSearchCV
    print("Đang tinh chỉnh Random Forest với GridSearchCV (cv=3)...")
    rf_pipe = Pipeline(steps=[
        ("preprocessor", build_preprocessor(num_features, cat_features)),
        ("model", RandomForestRegressor(random_state=42, n_jobs=-1)),
    ])

    param_grid = {
        "model__n_estimators": [100, 150],
        "model__max_depth": [15, 20],
        "model__min_samples_leaf": [3, 5],
    }

    grid = GridSearchCV(
        rf_pipe,
        param_grid=param_grid,
        cv=3,
        scoring="r2",
        n_jobs=-1,
        verbose=1,
    )
    grid.fit(X_train, y_train)

    best_rf_pipeline = grid.best_estimator_
    rf_preds = best_rf_pipeline.predict(X_test)
    rf_name = "Random Forest (GridSearchCV)"

    results.append({
        "Nhóm thuật toán": "Hiện đại (CLO3)",
        "Mô hình": rf_name,
        "RMSE": round(float(root_mean_squared_error(y_test, rf_preds)), 4),
        "MAE": round(float(mean_absolute_error(y_test, rf_preds)), 4),
        "R2": round(float(r2_score(y_test, rf_preds)), 4),
    })
    fitted_pipelines[rf_name] = best_rf_pipeline

    print(f"Tham số tối ưu của Random Forest: {grid.best_params_}")
    print(f"Điểm R² trung bình CV (3-fold): {grid.best_score_:.4f}")

    # 4. Tổng hợp bảng kết quả & chọn mô hình tốt nhất theo R²
    results_df = pd.DataFrame(results).sort_values(by="R2", ascending=False).reset_index(drop=True)
    print("\n=== BẢNG SO SÁNH HIỆU NĂNG CÁC MÔ HÌNH TRÊN TẬP TEST ===")
    print(results_df.to_string(index=False))

    best_row = results_df.iloc[0]
    best_model_name = best_row["Mô hình"]
    best_pipeline = fitted_pipelines[best_model_name]

    print("\n=== MÔ HÌNH TỐT NHẤT ===")
    print(f"Mô hình : {best_model_name}")
    print(f"RMSE    : {best_row['RMSE']:.4f} tỷ VNĐ")
    print(f"MAE     : {best_row['MAE']:.4f} tỷ VNĐ  (SV3 dùng để tính khoảng giá dự báo: y_hat ± {best_row['MAE']:.4f})")
    print(f"R²      : {best_row['R2']:.4f}")

    # 5. Lưu toàn bộ Pipeline tốt nhất (compress=3 để dung lượng < 100 MB)
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(best_pipeline, model_path, compress=3)
    size_mb = model_path.stat().st_size / (1024 * 1024)
    print(f"\nĐã lưu thành công {model_path} ({size_mb:.2f} MB)")
    assert size_mb < 100, f"Cảnh báo: file mô hình nặng {size_mb:.2f} MB (>= 100 MB)!"

    # 6. Kiểm thử nhanh khả năng dự báo trực tiếp cho SV3 (gồm cả giá trị NaN & quận lạ)
    loaded_pipe = joblib.load(model_path)
    sample_input = pd.DataFrame([
        {
            "quan": "Quận Cầu Giấy",
            "loai_hinh": "Nhà ngõ, hẻm",
            "phap_ly": "Đã có sổ",
            "dien_tich": 50.0,
            "so_tang": 4.0,
            "so_phong_ngu": 4.0,
            "mat_tien": 4.0,
            "dien_tich_su_dung": 200.0,
        },
        {
            "quan": "Huyện Mới Chưa Có Trong Train",
            "loai_hinh": np.nan,
            "phap_ly": np.nan,
            "dien_tich": 60.0,
            "so_tang": np.nan,
            "so_phong_ngu": 3.0,
            "mat_tien": np.nan,
            "dien_tich_su_dung": np.nan,
        },
    ])
    sample_preds = loaded_pipe.predict(sample_input)
    print("Kiểm thử pipeline.predict(df) thành công:")
    for i, pred in enumerate(sample_preds, 1):
        print(f"  Mẫu {i}: {pred:.2f} tỷ VNĐ (khoảng ± MAE: [{pred - best_row['MAE']:.2f}, {pred + best_row['MAE']:.2f}] tỷ)")


if __name__ == "__main__":
    main()
