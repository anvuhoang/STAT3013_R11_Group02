# Group 02 – STAT3013 | Healthcare & Cardio-Cerebrovascular Analytics

**Chủ đề:** Phân tích yếu tố nguy cơ tim mạch-tăng huyết áp và dự đoán đột quỵ  
**Dataset:** CDC BRFSS 2022 (244,530 quan sát, 42 features)  
**Target:** HadStroke (nhị phân: ~4.09% positive)

---

## Cấu trúc dự án

```text
.
├── data/
│   ├── raw/                # heart_2022_no_nans.csv (CDC BRFSS 2022 gốc)
│   ├── processed/          # data_clean.csv (dữ liệu đã làm sạch & mã hóa)
│   └── Data_Dictionary.md  # Từ điển dữ liệu chuẩn
├── notebooks/
│   ├── data_preprocessing.ipynb         # Module tiền xử lý
│   ├── descriptive_inferential.ipynb    # Phân tích mô tả & suy diễn
│   ├── regression.ipynb                 # Mô hình hồi quy
│   ├── sem_modeling.ipynb               # Mô hình SEM
│   ├── time_series.ipynb                # Chuỗi thời gian
│   └── machine_learning.ipynb           # MODULE 6: MACHINE LEARNING & XAI
├── src/                    # Helper scripts & pipeline dùng chung
├── reports/
│   └── figures/            # Bộ biểu đồ so sánh & giải thích XAI chính thức
├── models/                 # Mô hình phân loại đột quỵ tối ưu (best_stroke_model.pkl)
├── requirements.txt
└── README.md
```

---

## Module 6 – Machine Learning & XAI (Phân loại Đột quỵ)

File thực thi chính: `notebooks/machine_learning.ipynb`

### 1. Luồng thực hiện (Workflow)
1. **Thiết lập Pipeline & Phân chia dữ liệu**:
   - Tỷ lệ nhãn: 4.09% đột quỵ (mất cân bằng mẫu 1:23.4).
   - Phân chia **80% Train – 20% Test** phân tầng (`stratify=y`, `seed=42`).
   - Chuẩn hoá đặc trưng qua `StandardScaler` ngăn ngừa rò rỉ dữ liệu (data leakage).
2. **Huấn luyện mô hình cơ sở & Nhận diện nghịch lý độ chính xác**:
   - Logistic Regression, Decision Tree (depth=6), Random Forest (n=100).
   - Xuất Confusion Matrix chứng minh nghịch lý độ chính xác (Accuracy ~96% nhưng Recall ≈ 0.05-0.12).
3. **Kỹ thuật xử lý mất cân bằng**:
   - Over-sampling SMOTE và Cost-sensitive learning (`class_weight='balanced'`).
4. **Huấn luyện mô hình nâng cao & Tối ưu hóa Optuna**:
   - Logistic (SMOTE), Random Forest (SMOTE), XGBoost (SMOTE), LightGBM (Balanced), CatBoost (Balanced).
   - Tối ưu hóa siêu tham số LightGBM bằng Optuna.
5. **Đánh giá & So sánh toàn diện**:
   - Bảng tổng hợp so sánh tất cả mô hình theo 6 chỉ số: Accuracy, Balanced Accuracy, Precision, Recall, F1-Score (Macro), ROC-AUC, PR-AUC.
   - Xuất bộ biểu đồ so sánh vào `reports/figures/`.
6. **Giải thích mô hình (XAI)**:
   - **SHAP**: Beeswarm Plot, Bar Plot (Global Importance), Waterfall Plot cho 2 ca lâm sàng (Nguy cơ Cao vs Thấp).
   - **LIME**: Giải thích quyết định cục bộ cho từng bệnh nhân.
7. **Lưu trữ mô hình tốt nhất**:
   - Lưu trữ tại `models/best_stroke_model.pkl`.

---

### 2. Bộ biểu đồ chính thức (Lưu tại `reports/figures/`)

| Tên tệp biểu đồ | Nội dung biểu đồ |
|---|---|
| `baseline_confusion_matrices.png` | Ma trận nhầm lẫn của 3 mô hình cơ sở (Logistic, Decision Tree, Random Forest) |
| `model_comparison_roc_pr.png` | Đường cong ROC Curves và Precision-Recall (PR) Curves so sánh toàn bộ mô hình |
| `model_metrics_comparison.png` | Biểu đồ cột so sánh trực quan các chỉ số hiệu năng trên Test Set |
| `shap_summary.png` | SHAP Summary Beeswarm Plot & SHAP Bar Feature Importance |
| `shap_waterfall_cases.png` | Giải thích đóng góp từng đặc trưng trên 2 ca lâm sàng thực tế |
| `lime_explanation.png` | LIME Explainer phân tích cục bộ ca bệnh nhân nguy cơ cao |

---

### 3. Cài đặt & Chạy

```bash
# 1. Kích hoạt môi trường ảo
venv\Scripts\activate  # Windows

# 2. Cài đặt thư viện phụ thuộc
pip install -r requirements.txt

# 3. Khởi chạy Jupyter Notebook
jupyter notebook notebooks/machine_learning.ipynb
```

---

*Group 02 – STAT3013 – R11 | Healthcare & Cardio-Cerebrovascular Analytics*
