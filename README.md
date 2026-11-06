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
│   ├── descriptive.ipynb                # Thống kê mô tả (Table 1, EDA, phân nhóm, điểm nguy cơ)
│   ├── inferential.ipynb                # Thống kê suy diễn (kiểm định, hồi quy, tương tác, độ nhạy, công bằng)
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
   - Phân chia **64% Train – 16% Validation – 20% Test** phân tầng (`stratify=y`, `seed=42`) qua `split_train_val_test()`.
   - Chuẩn hoá biến liên tục bằng `StandardScaler` chỉ fit trên Train (không rò rỉ dữ liệu).
   - Bộ 25 cột đầu vào: nhân khẩu, BMI, lối sống, bệnh nền, sức khỏe tự báo cáo và `HighBloodPressure` (proxy tăng huyết áp tạo từ quy tắc, không phải huyết áp đo thật).
   - Loại các biến có khả năng là hậu quả của đột quỵ (`Difficulty*`), biến chăm sóc y tế/xét nghiệm (`ChestScan`, `LastCheckupTime`, vaccine, `HIVTesting`), Height và Weight.
2. **Mô hình cơ sở không trọng số & Nghịch lý độ chính xác**:
   - Logistic Regression, Random Forest không xử lý mất cân bằng: Accuracy ~96% nhưng Recall rất thấp.
3. **Xử lý mất cân bằng bằng cost-sensitive learning (không SMOTE, không sinh dữ liệu giả)**:
   - `class_weight='balanced'`, `scale_pos_weight`, `auto_class_weights='Balanced'`.
   - Ngưỡng quyết định chọn trên Validation: ngưỡng cao nhất vẫn giữ recall ≥ 0.75; xác suất hiệu chuẩn (isotonic) trên Validation.
   - Khoảng tin cậy 95% bằng bootstrap (500 lần) cho PR-AUC, ROC-AUC, recall, precision trên Test.
4. **Mô hình & Tối ưu hóa Optuna**:
   - Logistic, Random Forest, XGBoost, LightGBM, CatBoost (đều có trọng số lớp); LightGBM tối ưu bằng Optuna theo PR-AUC trên Validation.
   - Mô hình deep learning (MLP, TabNet) thuộc module riêng, chưa triển khai.
5. **Đánh giá & So sánh toàn diện (Test set, chấm một lần)**:
   - Accuracy, Balanced Accuracy, Precision, Recall, ROC-AUC, PR-AUC, Brier (thô và sau hiệu chuẩn).
   - Xuất bộ biểu đồ so sánh vào `reports/figures/machine_learning/`.
6. **Giải thích mô hình (XAI)**:
   - **SHAP**: tính trên toàn bộ Test set; Beeswarm, Bar (Global Importance) và 2 ca lâm sàng (Nguy cơ Cao vs Thấp).
   - **LIME**: Giải thích quyết định cục bộ cho một ca nguy cơ cao.
7. **Lưu trữ mô hình tốt nhất** (chọn theo PR-AUC trên Validation):
   - `models/stroke_model_bundle.pkl` gồm mô hình, danh sách đặc trưng, ngưỡng và bộ hiệu chuẩn.

---

### 2. Bộ biểu đồ chính thức (Lưu tại `reports/figures/machine_learning/`)

| Tên tệp biểu đồ | Nội dung biểu đồ |
|---|---|
| `baseline_confusion_matrices.png` | Ma trận nhầm lẫn của 3 mô hình cơ sở (Logistic, Decision Tree, Random Forest) |
| `model_comparison_roc_pr.png` | Đường cong ROC Curves và Precision-Recall (PR) Curves so sánh toàn bộ mô hình |
| `model_metrics_comparison.png` | Biểu đồ cột so sánh trực quan các chỉ số hiệu năng trên Test Set |
| `confusion_matrices.png` | Ma trận nhầm lẫn của các mô hình có trọng số tại ngưỡng chọn trên Validation |
| `calibration_curve.png` | Đường cong hiệu chuẩn trước và sau isotonic |
| `shap_summary.png` | SHAP Summary Beeswarm Plot |
| `shap_importance.png` | SHAP Bar Feature Importance |
| `shap_waterfall_cases.png` | Giải thích đóng góp từng đặc trưng trên 2 ca lâm sàng thực tế |
| `lime_explanation.png` | LIME Explainer phân tích cục bộ ca bệnh nhân nguy cơ cao |

Hình của các notebook khác nằm trong thư mục cùng tên: `descriptive/`, `inferential/`, `deep_learning/`, `regression/`, `sem_modeling/`.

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
