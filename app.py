"""
Ứng dụng Web Demo Streamlit cho đồ án DT01:
Dự báo giá nhà Hà Nội & Giải thích yếu tố ảnh hưởng (Lớp IT24M - Nhóm 01).

Chạy ứng dụng từ thư mục gốc repository:
    streamlit run app.py
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ==============================================================================
# CẤU HÌNH TRANG & HẰNG SỐ
# ==============================================================================
st.set_page_config(
    page_title="Dự báo giá nhà Hà Nội - DT01",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "clean_housing_hanoi.csv"
MODEL_PATH = BASE_DIR / "models" / "best_pipeline.joblib"

MAE_TY = 1.0532
RMSE_TY = 1.6961
R2_SCORE = 0.6073

REQUIRED_INPUT_COLS = [
    "quan",
    "loai_hinh",
    "phap_ly",
    "dien_tich",
    "so_tang",
    "so_phong_ngu",
    "mat_tien",
]
NUMERIC_INPUT_COLS = ["dien_tich", "so_tang", "so_phong_ngu", "mat_tien"]
PIPELINE_FEATURES = [
    "quan",
    "loai_hinh",
    "phap_ly",
    "dien_tich",
    "so_tang",
    "so_phong_ngu",
    "mat_tien",
    "dien_tich_su_dung",
]

LOAI_HINH_OPTIONS = [
    "Nhà ngõ, hẻm",
    "Nhà mặt phố, mặt tiền",
    "Nhà phố liền kề",
    "Nhà biệt thự",
]
PHAP_LY_OPTIONS = [
    "Đã có sổ",
    "Đang chờ sổ",
    "Giấy tờ khác",
]

# Tinh chỉnh giao diện sáng sủa, tối giản, học thuật
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 1.5rem;
        }
        div[data-testid="stMetric"] {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 12px 16px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# NẠP MÔ HÌNH & DỮ LIỆU (CACHING)
# ==============================================================================
@st.cache_resource
def load_model():
    """Nạp toàn bộ Pipeline (ColumnTransformer + GradientBoostingRegressor)."""
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data() -> pd.DataFrame:
    """Đọc dữ liệu nhà ở Hà Nội đã làm sạch phục vụ danh mục và EDA."""
    return pd.read_csv(DATA_PATH)


def build_feature_importance_df(pipeline, top_n: int = 10) -> pd.DataFrame:
    """Trích xuất Top N đặc trưng quan trọng nhất trực tiếp từ Pipeline."""
    raw_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    clean_names = [
        name.replace("num__", "").replace("cat__", "") for name in raw_names
    ]
    importances = pipeline.named_steps["model"].feature_importances_
    fi_df = (
        pd.DataFrame({"feature": clean_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return fi_df


def plot_feature_importance(fi_df: pd.DataFrame) -> plt.Figure:
    """Vẽ biểu đồ cột ngang Top 10 Feature Importance."""
    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=140)
    y_pos = np.arange(len(fi_df))
    colors = ["#1d4ed8" if i < 3 else "#64748b" for i in range(len(fi_df))]

    bars = ax.barh(y_pos, fi_df["importance"], color=colors, height=0.66)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(fi_df["feature"], fontsize=9.5)
    ax.invert_yaxis()

    max_val = float(fi_df["importance"].max()) if len(fi_df) > 0 else 1.0
    ax.set_xlim(0, max_val * 1.22)
    ax.set_xlabel("Mức độ quan trọng (Feature Importance)", fontsize=10)
    ax.set_title(
        "Top 10 yếu tố ảnh hưởng mạnh nhất đến giá nhà",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, val in zip(bars, fi_df["importance"]):
        ax.text(
            bar.get_width() + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            ha="left",
            fontsize=9,
            color="#1e293b",
        )

    fig.tight_layout()
    return fig


def plot_district_unit_price(
    df: pd.DataFrame, selected_quan: str, show_all: bool
) -> tuple[plt.Figure, int, bool]:
    """Vẽ biểu đồ so sánh đơn giá trung bình (triệu/m²) theo quận/huyện."""
    district_stats = (
        df.groupby("quan", as_index=False)
        .agg(
            so_tin=("don_gia_trieu_m2", "count"),
            don_gia_tb=("don_gia_trieu_m2", "mean"),
        )
    )
    if not show_all:
        district_stats = district_stats[district_stats["so_tin"] >= 100]

    district_stats = district_stats.sort_values(
        "don_gia_tb", ascending=False
    ).reset_index(drop=True)

    fig_height = max(4.8, 0.31 * len(district_stats) + 1.0)
    fig, ax = plt.subplots(figsize=(7.6, fig_height), dpi=140)

    y_pos = np.arange(len(district_stats))
    is_selected = district_stats["quan"] == selected_quan
    selected_visible = bool(is_selected.any())
    colors = ["#dc2626" if sel else "#3b82f6" for sel in is_selected]

    bars = ax.barh(y_pos, district_stats["don_gia_tb"], color=colors, height=0.68)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(district_stats["quan"], fontsize=9)
    ax.invert_yaxis()

    max_val = (
        float(district_stats["don_gia_tb"].max())
        if len(district_stats) > 0
        else 100.0
    )
    ax.set_xlim(0, max_val * 1.24)
    ax.set_xlabel("Đơn giá trung bình (triệu VNĐ/m²)", fontsize=10)
    title_suffix = "tất cả 29 quận/huyện" if show_all else "15 quận/huyện có ≥ 100 tin"
    ax.set_title(
        f"So sánh đơn giá trung bình theo khu vực ({title_suffix})",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, (_, row) in zip(bars, district_stats.iterrows()):
        ax.text(
            bar.get_width() + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{row['don_gia_tb']:.1f} (n={int(row['so_tin']):,})",
            va="center",
            ha="left",
            fontsize=8.3,
            color="#1e293b",
        )

    fig.tight_layout()
    return fig, len(district_stats), selected_visible


def predict_single(pipeline, input_row: dict) -> dict:
    """Thực hiện dự báo cho 1 căn nhà từ 7 trường thô (tự tính dien_tich_su_dung)."""
    row_with_derived = dict(input_row)
    row_with_derived["dien_tich_su_dung"] = (
        float(row_with_derived["dien_tich"]) * float(row_with_derived["so_tang"])
    )
    input_df = pd.DataFrame([row_with_derived], columns=PIPELINE_FEATURES)
    pred = float(pipeline.predict(input_df)[0])
    raw_low = pred - MAE_TY
    low = max(0.0, raw_low)
    high = pred + MAE_TY
    don_gia = (pred * 1000.0) / float(row_with_derived["dien_tich"])
    return {
        "pred": pred,
        "raw_low": raw_low,
        "low": low,
        "high": high,
        "don_gia": don_gia,
        "dien_tich_su_dung": row_with_derived["dien_tich_su_dung"],
    }


def make_sample_csv_bytes() -> bytes:
    """Tạo nội dung CSV mẫu gồm 3 ví dụ hợp lệ với 7 cột đầu vào."""
    sample_df = pd.DataFrame(
        [
            {
                "quan": "Quận Cầu Giấy",
                "loai_hinh": "Nhà ngõ, hẻm",
                "phap_ly": "Đã có sổ",
                "dien_tich": 45.0,
                "so_tang": 4,
                "so_phong_ngu": 4,
                "mat_tien": 4.0,
            },
            {
                "quan": "Quận Hoàn Kiếm",
                "loai_hinh": "Nhà mặt phố, mặt tiền",
                "phap_ly": "Đã có sổ",
                "dien_tich": 70.0,
                "so_tang": 5,
                "so_phong_ngu": 5,
                "mat_tien": 5.0,
            },
            {
                "quan": "Huyện Hoài Đức",
                "loai_hinh": "Nhà ngõ, hẻm",
                "phap_ly": "Đang chờ sổ",
                "dien_tich": 35.0,
                "so_tang": 3,
                "so_phong_ngu": 2,
                "mat_tien": 3.5,
            },
        ]
    )
    return sample_df.to_csv(index=False).encode("utf-8-sig")


# ==============================================================================
# KHỞI TẠO & TIÊU ĐỀ
# ==============================================================================
pipeline = load_model()
df_clean = load_data()
quan_options = sorted(df_clean["quan"].dropna().unique().tolist())

st.title("Hệ thống Dự báo Giá nhà Hà Nội & Giải thích Yếu tố Ảnh hưởng")
st.caption(
    "Đồ án môn Học máy (DT01) — Lớp IT24M, Nhóm 01 | "
    "Mô hình Gradient Boosting Regressor huấn luyện trên 76.908 tin đăng bất động sản Hà Nội."
)

tab1, tab2 = st.tabs(["Dự báo & Phân tích", "Dự báo hàng loạt (CSV)"])


# ==============================================================================
# TAB 1: DỰ BÁO & PHÂN TÍCH
# ==============================================================================
with tab1:
    st.subheader("1. Nhập thông số bất động sản")
    default_quan_idx = (
        quan_options.index("Quận Cầu Giấy") if "Quận Cầu Giấy" in quan_options else 0
    )

    with st.form("housing_prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            quan = st.selectbox(
                "Quận / Huyện / Thị xã",
                options=quan_options,
                index=default_quan_idx,
            )
            loai_hinh = st.selectbox(
                "Loại hình nhà ở",
                options=LOAI_HINH_OPTIONS,
                index=0,
            )
            phap_ly = st.selectbox(
                "Tình trạng pháp lý",
                options=PHAP_LY_OPTIONS,
                index=0,
            )

        with col2:
            dien_tich = st.number_input(
                "Diện tích đất (m²)",
                min_value=15.0,
                max_value=200.0,
                value=40.0,
                step=1.0,
                format="%.1f",
            )
            so_tang = st.number_input(
                "Số tầng",
                min_value=1,
                max_value=12,
                value=4,
                step=1,
            )
            so_phong_ngu = st.number_input(
                "Số phòng ngủ",
                min_value=1,
                max_value=11,
                value=3,
                step=1,
            )

        with col3:
            mat_tien = st.number_input(
                "Mặt tiền (m)",
                min_value=1.0,
                max_value=30.0,
                value=4.0,
                step=0.5,
                format="%.1f",
            )
            st.info(
                f"Diện tích sử dụng tự tính: **{dien_tich * so_tang:,.1f} m²**\n\n"
                "*(Công thức: Diện tích đất × Số tầng — tự động tính khi bấm dự báo)*"
            )
            submitted = st.form_submit_button(
                "Dự báo giá nhà", type="primary", width="stretch"
            )

    # Luôn hiển thị kết quả với giá trị hiện tại/mặc định và cập nhật khi submit
    result = predict_single(
        pipeline,
        {
            "quan": quan,
            "loai_hinh": loai_hinh,
            "phap_ly": phap_ly,
            "dien_tich": float(dien_tich),
            "so_tang": float(so_tang),
            "so_phong_ngu": float(so_phong_ngu),
            "mat_tien": float(mat_tien),
        },
    )

    st.subheader("2. Kết quả dự báo")
    m1, m2, m3 = st.columns(3)
    m1.metric(
        label="Giá dự báo ước lượng",
        value=f"{result['pred']:.2f} tỷ VNĐ",
    )
    m2.metric(
        label=f"Khoảng dự báo tham khảo (± {MAE_TY:.4f} tỷ)",
        value=f"[{result['low']:.2f} ; {result['high']:.2f}] tỷ VNĐ",
    )
    m3.metric(
        label="Đơn giá ước lượng",
        value=f"{result['don_gia']:.1f} triệu VNĐ/m²",
    )

    if result["raw_low"] < 0:
        st.caption(
            f"Ghi chú: Cận dưới tính thô là {result['raw_low']:.2f} tỷ VNĐ (< 0) "
            "nên đã được kẹp về 0,00 tỷ VNĐ để đảm bảo tính hợp lý."
        )

    # Đối chiếu nhanh các căn tương tự trong dữ liệu sạch
    similar_df = df_clean[
        (df_clean["quan"] == quan)
        & (df_clean["loai_hinh"] == loai_hinh)
        & (df_clean["dien_tich"].between(dien_tich - 10.0, dien_tich + 10.0))
    ]
    if len(similar_df) > 0:
        s_min = similar_df["gia_ty"].min()
        s_med = similar_df["gia_ty"].median()
        s_max = similar_df["gia_ty"].max()
        st.markdown(
            f"**Đối chiếu dữ liệu thực tế:** Có **{len(similar_df):,}** căn tương tự "
            f"tại **{quan}** (*{loai_hinh}*, diện tích {max(0.0, dien_tich - 10):.0f}–{dien_tich + 10:.0f} m²) "
            f"với mức giá thực tế: tối thiểu **{s_min:.2f} tỷ**, trung vị **{s_med:.2f} tỷ**, "
            f"tối đa **{s_max:.2f} tỷ VNĐ**."
        )
    else:
        st.markdown(
            f"**Đối chiếu dữ liệu thực tế:** Không có bản ghi nào cùng lúc khớp "
            f"**{quan}**, **{loai_hinh}** và khoảng diện tích "
            f"{max(0.0, dien_tich - 10):.0f}–{dien_tich + 10:.0f} m² trong tập dữ liệu."
        )

    st.info(
        "**Lưu ý giới hạn mô hình:** Dữ liệu được thu thập tại mốc tháng 08/2020 nên kết quả chỉ mang tính "
        "tham khảo học thuật. Đối với phân khúc nhà có giá trị thực tế ≥ 10 tỷ VNĐ, mô hình có xu hướng "
        "dự báo thấp hơn thực tế (độ lệch trung bình khoảng +4,07 tỷ VNĐ trên tập kiểm thử)."
    )

    st.divider()
    st.subheader("3. Giải thích mô hình & Bối cảnh thị trường theo quận/huyện")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        fi_df = build_feature_importance_df(pipeline, top_n=10)
        fig_fi = plot_feature_importance(fi_df)
        st.pyplot(fig_fi)
        plt.close(fig_fi)
        st.markdown(
            """
            **Nhận xét yếu tố ảnh hưởng (từ Pipeline):**
            - `dien_tich` (~57,13%): Diện tích đất là yếu tố chi phối mạnh nhất đến tổng giá nhà.
            - `loai_hinh_Nhà ngõ, hẻm` (~15,28%): Phân biệt rõ mức giá giữa nhà trong ngõ/hẻm và nhà mặt phố, biệt thự.
            - `dien_tich_su_dung` (~6,23%): Biến tạo mới (`dien_tich × so_tang`) phản ánh tổng quy mô sử dụng, đứng thứ 3 về mức đóng góp.
            """
        )

    with chart_col2:
        show_all_districts = st.checkbox(
            "Hiển thị cả 29 quận/huyện (gồm huyện ít tin)", value=False
        )
        fig_dist, shown_count, selected_visible = plot_district_unit_price(
            df_clean, selected_quan=quan, show_all=show_all_districts
        )
        st.pyplot(fig_dist)
        plt.close(fig_dist)

        if not selected_visible:
            st.caption(
                f"Khu vực đang chọn (**{quan}**) có dưới 100 tin đăng nên tạm ẩn ở chế độ mặc định. "
                "Tích chọn ô phía trên để xem đầy đủ cả 29 quận/huyện."
            )
        else:
            st.caption(
                f"Thanh màu đỏ đánh dấu khu vực đang chọn (**{quan}**). "
                "Chú thích: Có 14 huyện/thị xã dưới 100 tin đăng (trong đó Ba Vì, Mỹ Đức, Phú Xuyên, Phúc Thọ chỉ có 1 tin), "
                "nên mặc định chỉ xếp hạng 15 quận/huyện đủ độ tin cậy thống kê."
            )


# ==============================================================================
# TAB 2: DỰ BÁO HÀNG LOẠT (CSV)
# ==============================================================================
with tab2:
    st.subheader("Dự báo giá nhà hàng loạt từ tệp CSV")
    st.markdown(
        "Tải xuống tệp CSV mẫu để xem đúng định dạng 7 cột đầu vào "
        "(`quan`, `loai_hinh`, `phap_ly`, `dien_tich`, `so_tang`, `so_phong_ngu`, `mat_tien`), "
        "sau đó tải lên tệp của bạn để nhận kết quả dự báo."
    )

    st.download_button(
        label="Tải tệp CSV mẫu (mau_du_bao_gia_nha.csv)",
        data=make_sample_csv_bytes(),
        file_name="mau_du_bao_gia_nha.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader(
        "Chọn tệp CSV cần dự báo",
        type=["csv"],
    )

    if uploaded_file is not None:
        try:
            raw_batch_df = pd.read_csv(uploaded_file)
        except Exception as exc:
            st.error(f"Không thể đọc tệp CSV: {exc}")
            raw_batch_df = None

        if raw_batch_df is not None:
            missing_cols = [
                col for col in REQUIRED_INPUT_COLS if col not in raw_batch_df.columns
            ]
            if missing_cols:
                st.error(
                    "Tệp CSV thiếu các cột bắt buộc sau: "
                    + ", ".join(f"`{c}`" for c in missing_cols)
                )
            elif len(raw_batch_df) == 0:
                st.warning("Tệp CSV không có dòng dữ liệu nào.")
            else:
                work_df = raw_batch_df.copy()

                # Kiểm tra tính hợp lệ của các cột số (> 0)
                invalid_mask = pd.Series(False, index=work_df.index)
                for num_col in NUMERIC_INPUT_COLS:
                    converted = pd.to_numeric(work_df[num_col], errors="coerce")
                    # Lỗi nếu giá trị gốc không phải NaN nhưng ép kiểu thất bại, hoặc <= 0
                    non_numeric = work_df[num_col].notna() & converted.isna()
                    non_positive = converted <= 0
                    invalid_mask = invalid_mask | non_numeric | non_positive
                    work_df[num_col] = converted

                # Cần dien_tich hợp lệ (> 0) để tính đơn giá (triệu/m²)
                invalid_mask = invalid_mask | work_df["dien_tich"].isna()

                if invalid_mask.any():
                    bad_rows = (work_df.index[invalid_mask] + 1).tolist()
                    st.warning(
                        f"Phát hiện {int(invalid_mask.sum())} dòng không hợp lệ "
                        f"(giá trị ≤ 0, không phải số hoặc thiếu `dien_tich` tại dòng CSV thứ: "
                        f"{bad_rows[:15]}{'...' if len(bad_rows) > 15 else ''}). "
                        "Các dòng này sẽ được bỏ qua khi dự báo."
                    )

                valid_df = work_df.loc[~invalid_mask].copy()
                if len(valid_df) == 0:
                    st.error(
                        "Không còn dòng hợp lệ nào để dự báo. Vui lòng kiểm tra lại dữ liệu đầu vào."
                    )
                else:
                    if "dien_tich_su_dung" not in valid_df.columns:
                        valid_df["dien_tich_su_dung"] = (
                            valid_df["dien_tich"] * valid_df["so_tang"]
                        )
                    else:
                        valid_df["dien_tich_su_dung"] = pd.to_numeric(
                            valid_df["dien_tich_su_dung"], errors="coerce"
                        )
                        missing_dts = valid_df["dien_tich_su_dung"].isna()
                        valid_df.loc[missing_dts, "dien_tich_su_dung"] = (
                            valid_df.loc[missing_dts, "dien_tich"]
                            * valid_df.loc[missing_dts, "so_tang"]
                        )

                    # Truyền thẳng đúng 8 cột vào Pipeline (tuyệt đối không đưa don_gia_trieu_m2 vào X)
                    preds = pipeline.predict(valid_df[PIPELINE_FEATURES])
                    preds = np.asarray(preds, dtype=float)

                    output_df = valid_df.copy()
                    output_df["gia_du_bao_ty"] = np.round(preds, 2)
                    output_df["khoang_thap_ty"] = np.round(
                        np.maximum(0.0, preds - MAE_TY), 2
                    )
                    output_df["khoang_cao_ty"] = np.round(preds + MAE_TY, 2)
                    output_df["don_gia_trieu_m2"] = np.round(
                        (preds * 1000.0) / output_df["dien_tich"], 1
                    )

                    st.success(
                        f"Đã dự báo thành công cho **{len(output_df):,}** bất động sản."
                    )
                    st.dataframe(output_df)

                    result_csv = output_df.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        label="Tải xuống kết quả dự báo (CSV)",
                        data=result_csv,
                        file_name="ket_qua_du_bao_gia_nha.csv",
                        mime="text/csv",
                        type="primary",
                    )


# ==============================================================================
# CHÂN TRANG
# ==============================================================================
st.divider()
st.caption(
    f"Lớp IT24M – Nhóm 01 | DT01: Dự báo giá nhà Hà Nội | "
    f"Mô hình: Gradient Boosting Regressor (RMSE: {RMSE_TY:.4f} | MAE: {MAE_TY:.4f} | R²: {R2_SCORE:.4f})"
)
