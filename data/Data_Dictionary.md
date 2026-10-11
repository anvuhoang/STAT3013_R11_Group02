# 📖 DATA DICTIONARY (TỪ ĐIỂN DỮ LIỆU)

**Đề tài:** Analyzing Cardio-Hypertensive Risk Factors and Forecasting Stroke Occurrence  
**Nguồn dữ liệu gốc:** U.S. Centers for Disease Control and Prevention (CDC) — Behavioral Risk Factor Surveillance System (BRFSS 2022)  
**Quy mô tập dữ liệu sạch (`data_clean.csv`):** ~244.500 bản ghi, 42 cột đặc trưng số, 0% giá trị khuyết thiếu (No missing values / NaNs).

**Link tải dữ liệu gốc:** https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease/data.

---

## 1. QUY ƯỚC MÃ HÓA CHUNG (GENERAL ENCODING STANDARDS)

* **Biến nhị phân (Binary Variables):** Mã hóa dạng `1` (Có bệnh / Yes / Male) và `0` (Không bệnh / No / Female).
* **Biến thứ bậc (Ordinal Variables):** Mã hóa thành số nguyên tăng dần (`0, 1, 2, ...`) theo mức độ tăng dần của bệnh lý hoặc sức khỏe.
* **Biến liên tục (Continuous Variables):** Giữ nguyên đơn vị đo lường y tế chuẩn (kg, mét, giờ, ngày).
* **Biến danh mục (Categorical Variables):** Sử dụng kỹ thuật One-Hot Encoding (`RaceEthnicityCategory`).

---

## 2. BẢNG MÔ TẢ CHI TIẾT CÁC BIẾN SỐ (FEATURE SPECIFICATIONS)

### NHÓM I: BIẾN MỤC TIÊU CỐT LÕI (TARGET VARIABLE)

| Tên biến | Kiểu dữ liệu | Ý nghĩa lâm sàng | Giá trị & Quy ước mã hóa | Ghi chú trong mô hình |
| :--- | :---: | :--- | :--- | :--- |
| **`HadStroke`** | `int64` | Tiền sử từng bị đột quỵ não (Stroke Occurrence). | • `1`: Đã từng bị đột quỵ<br>• `0`: Chưa từng bị | **Biến phụ thuộc chính ($y$)** trong tất cả các mô hình ML, Hồi quy và SEM. |

---

### NHÓM II: YẾU TỐ TIM MẠCH, HUYẾT ÁP & CHUYỂN HÓA (CARDIO-HYPERTENSIVE & METABOLIC)

| Tên biến | Kiểu dữ liệu | Ý nghĩa lâm sàng | Giá trị & Quy ước mã hóa | Ghi chú trong mô hình |
| :--- | :---: | :--- | :--- | :--- |
| **`HighBloodPressure`** | `int64` | Chỉ số đại diện Tăng huyết áp (Clinical Hypertension Proxy). | • `1`: Có tăng huyết áp<br>• `0`: Bình thường | **Feature Engineering** chuẩn AHA từ tổn thương tim, thận, béo phì và tuổi cao. |
| **`HadHeartAttack`** | `int64` | Tiền sử từng bị nhồi máu cơ tim (Myocardial Infarction). | • `1`: Có<br>• `0`: Không | Biến nguy cơ tim mạch trọng yếu; đưa vào Hồi quy Logistic, SEM, ML. |
| **`HadAngina`** | `int64` | Tiền sử đau thắt ngực hoặc bệnh mạch vành (Angina / CAD). | • `1`: Có<br>• `0`: Không | Chỉ dấu bệnh lý mạch máu xơ vữa mạn tính. |
| **`HadDiabetes`** | `int64` | Bệnh đái tháo đường (Diabetes Mellitus). | • `1`: Đã chẩn đoán tiểu đường<br>• `0`: Không | Yếu tố làm tổn thương nội mạc mạch máu não. |
| **`HadKidneyDisease`**| `int64` | Tiền sử bệnh thận mạn tính (Chronic Kidney Disease). | • `1`: Có bệnh thận<br>• `0`: Không | Biến chứng cơ quan đích do huyết áp và chuyển hóa. |
| **`BMI`** | `float64` | Chỉ số khối cơ thể (Body Mass Index) ($kg/m^2$). | Đo liên tục: $12.0 \le \text{BMI} \le 70.0$ | Đã lọc ngoại lai phi thực tế; dùng kiểm định T-test & Hồi quy. |
| **`HeightInMeters`** | `float64` | Chiều cao của bệnh nhân (mét). | Giá trị thực: $0.91 \le h \le 2.41$ | Dùng để kiểm tra tương quan thể trạng. |
| **`WeightInKilograms`**| `float64`| Cân nặng của bệnh nhân (kilogram). | Giá trị thực: $28.0 \le w \le 292.0$ | Kết hợp tính toán béo phì. |

---

### NHÓM III: LỐI SỐNG & HÀNH VI SỨC KHỎE (LIFESTYLE & BEHAVIORAL FACTORS)

| Tên biến | Kiểu dữ liệu | Ý nghĩa lâm sàng | Giá trị & Quy ước mã hóa | Ghi chú trong mô hình |
| :--- | :---: | :--- | :--- | :--- |
| **`SmokerStatus`** | `int64` | Tình trạng hút thuốc lá truyền thống. | • `0`: Chưa từng hút (Never)<br>• `1`: Đã cai thuốc (Former)<br>• `2`: Hút thỉnh thoảng (Some days)<br>• `3`: Hút hàng ngày (Every day) | Mã hóa thứ bậc (Ordinal); đo lường lối sống trong mô hình SEM. |
| **`ECigaretteUsage`** | `int64` | Mức độ sử dụng thuốc lá điện tử (Vape). | • `0`: Chưa từng dùng<br>• `1`: Hiện không dùng<br>• `2`: Dùng thỉnh thoảng<br>• `3`: Dùng hàng ngày | Biến đo lường nguy cơ nicotin thế hệ mới. |
| **`AlcoholDrinkers`** | `int64` | Thói quen sử dụng rượu bia trong 30 ngày qua. | • `1`: Có uống rượu bia<br>• `0`: Không | Đưa vào Chi-square và nhân tố Lối sống trong SEM. |
| **`PhysicalActivities`**| `int64` | Có tham gia hoạt động thể chất/thể dục hay không. | • `1`: Có vận động<br>• `0`: Lười vận động | Yếu tố bảo vệ tim mạch (Protective factor). |
| **`SleepHours`** | `float64` | Số giờ ngủ trung bình trong 24 giờ. | Đo liên tục: $3.0 \le \text{SleepHours} \le 18.0$ | Rối loạn giấc ngủ (<6h hoặc >9h) là nguy cơ tim mạch. |

---

### NHÓM IV: SỨC KHỎE TỔNG QUÁT & SUY GIẢM THỂ CHẤT (HEALTH STATUS & IMPAIRMENT)

| Tên biến | Kiểu dữ liệu | Ý nghĩa lâm sàng | Giá trị & Quy ước mã hóa | Ghi chú trong mô hình |
| :--- | :---: | :--- | :--- | :--- |
| **`GeneralHealth`** | `int64` | Đánh giá chủ quan về sức khỏe bản thân. | • `0`: Kém (Poor)<br>• `1`: Trung bình (Fair)<br>• `2`: Tốt (Good)<br>• `3`: Rất tốt (Very good)<br>• `4`: Tuyệt vời (Excellent) | Biến đo lường mức độ cảm nhận sức khỏe bệnh nhân (Patient Well-being). |
| **`PhysicalHealthDays`**| `float64`| Số ngày bị đau ốm thể chất trong 30 ngày qua. | Giá trị từ `0.0` đến `30.0` ngày. | Dùng phân tích phương sai One-Way ANOVA giữa các nhóm tuổi. |
| **`MentalHealthDays`** | `float64`| Số ngày bị stress, căng thẳng, trầm cảm trong tháng. | Giá trị từ `0.0` đến `30.0` ngày. | Đo lường gánh nặng sức khỏe tinh thần. |
| **`RemovedTeeth`** | `int64` | Số lượng răng bị mất do sâu răng hoặc bệnh nướu. | • `0`: Không mất cái nào<br>• `1`: Mất 1 đến 5 răng<br>• `2`: Mất từ 6 răng trở lên<br>• `3`: Mất toàn bộ răng | Chỉ dấu viêm nhiễm mạn tính và lão hóa. |
| **`DifficultyWalking`** | `int64` | Khó khăn nghiêm trọng khi đi bộ hoặc leo cầu thang. | • `1`: Có khó khăn<br>• `0`: Không | Biến đo lường suy giảm chức năng vận động. |
| **`DifficultyConcentrating`**| `int64`| Khó khăn khi tập trung, ghi nhớ hoặc ra quyết định. | • `1`: Có khó khăn<br>• `0`: Không | Chỉ dấu suy giảm nhận thức thần kinh. |
| **`DifficultyDressingBathing`**| `int64`| Khó khăn khi tự mặc quần áo hoặc tự tắm rửa. | • `1`: Có khó khăn<br>• `0`: Không | Đo lường mức độ phụ thuộc sinh hoạt hàng ngày (ADL). |
| **`DifficultyErrands`** | `int64` | Khó khăn khi tự đi làm việc vặt hoặc đi khám bệnh một mình.| • `1`: Có khó khăn<br>• `0`: Không | Suy giảm chức năng xã hội. |
| **`DeafOrHardOfHearing`** | `int64`| Khiếm thính hoặc điếc. | • `1`: Có<br>• `0`: Không | Biến suy giảm giác quan. |
| **`BlindOrVisionDifficulty`**| `int64`| Khiếm thị hoặc mù lòa (kể cả khi đã đeo kính). | • `1`: Có<br>• `0`: Không | Biến suy giảm thị lực (thường liên quan biến chứng tiểu đường). |

---

### NHÓM V: BỆNH LÝ MẠN TÍNH ĐỒNG MẮC (CO-MORBIDITIES)

| Tên biến | Kiểu dữ liệu | Ý nghĩa lâm sàng | Giá trị & Quy ước mã hóa | Ghi chú trong mô hình |
| :--- | :---: | :--- | :--- | :--- |
| **`HadAsthma`** | `int64` | Từng được chẩn đoán mắc hen suyễn. | • `1`: Có<br>• `0`: Không | Bệnh lý hô hấp dị ứng. |
| **`HadCOPD`** | `int64` | Bệnh phổi tắc nghẽn mạn tính (Khí phế thũng / Viêm phế quản).| • `1`: Có<br>• `0`: Không | Thường đồng mắc ở bệnh nhân hút thuốc lá nặng. |
| **`HadDepressiveDisorder`**| `int64`| Từng được chẩn đoán rối loạn trầm cảm. | • `1`: Có<br>• `0`: Không | Yếu tố tâm lý xã hội ảnh hưởng tuân thủ điều trị. |
| **`HadArthritis`** | `int64` | Từng được chẩn đoán viêm khớp / thoái hóa khớp. | • `1`: Có<br>• `0`: Không | Bệnh lý viêm mạn tính phổ biến ở người cao tuổi. |
| **`HadSkinCancer`** | `int64` | Tiền sử ung thư da. | • `1`: Có<br>• `0`: Không | Bệnh lý ung thư biểu mô. |

---

### NHÓM VI: Y TẾ DỰ PHÒNG & TIỀN SỬ KHÁM BỆNH (PREVENTIVE HEALTHCARE)

| Tên biến | Kiểu dữ liệu | Ý nghĩa lâm sàng | Giá trị & Quy ước mã hóa | Ghi chú trong mô hình |
| :--- | :---: | :--- | :--- | :--- |
| **`LastCheckupTime`** | `int64` | Khoảng thời gian từ lần khám tổng quát định kỳ gần nhất.| • `0`: Dưới 1 năm trước<br>• `1`: Từ 1 đến dưới 2 năm<br>• `2`: Từ 2 đến dưới 5 năm<br>• `3`: Từ 5 năm trước trở lên | Đo lường mức độ tiếp cận và chủ động theo dõi y tế. |
| **`ChestScan`** | `int64` | Từng chụp X-quang hoặc CT cắt lớp lồng ngực. | • `1`: Có chụp<br>• `0`: Chưa | Chỉ dấu tầm soát tim phổi. |
| **`FluVaxLast12`** | `int64` | Có tiêm vắc xin cúm trong 12 tháng qua hay không. | • `1`: Có tiêm<br>• `0`: Không | Hành vi phòng ngừa bệnh đường hô hấp. |
| **`PneumoVaxEver`** | `int64` | Đã từng tiêm vắc xin phế cầu khuẩn (Pneumococcal). | • `1`: Đã từng tiêm<br>• `0`: Chưa | Thường chỉ định cho người cao tuổi hoặc bệnh nền. |
| **`TetanusLast10Tdap`**| `int64` | Có tiêm phòng uốn ván (Tdap) trong 10 năm qua không. | • `1`: Có tiêm<br>• `0`: Không | Tiêm phòng định kỳ người lớn. |
| **`HIVTesting`** | `int64` | Từng xét nghiệm HIV hay chưa. | • `1`: Đã từng<br>• `0`: Chưa | Tầm soát miễn dịch. |
| **`CovidPos`** | `int64` | Tiền sử từng nhiễm Covid-19 (xác nhận y tế hoặc test nhanh).| • `1`: Từng nhiễm Covid-19<br>• `0`: Chưa từng | Yếu tố hậu Covid và viêm tắc mạch máu. |
| **`HighRiskLastYear`** | `int64` | Từng có hành vi nguy cơ cao trong năm qua. | • `1`: Có<br>• `0`: Không | Nhóm nguy cơ dịch tễ. |

---

### NHÓM VII: NHÂN KHẨU HỌC (DEMOGRAPHICS)

| Tên biến | Kiểu dữ liệu | Ý nghĩa lâm sàng | Giá trị & Quy ước mã hóa | Ghi chú trong mô hình |
| :--- | :---: | :--- | :--- | :--- |
| **`Sex`** | `int64` | Giới tính sinh học của bệnh nhân. | • `1`: Nam giới (Male)<br>• `0`: Nữ giới (Female) | Biến kiểm soát (Control variable) quan trọng. |
| **`AgeCategory`** | `int64` | Nhóm tuổi phân tầng của bệnh nhân. | • `0`: 18–24 tuổi &nbsp;&nbsp;• `7`: 55–59 tuổi<br>• `1`: 25–29 tuổi &nbsp;&nbsp;• `8`: 60–64 tuổi<br>• `2`: 30–34 tuổi &nbsp;&nbsp;• `9`: 65–69 tuổi<br>• `3`: 35–39 tuổi &nbsp;&nbsp;• `10`: 70–74 tuổi<br>• `4`: 40–44 tuổi &nbsp;&nbsp;• `11`: 75–79 tuổi<br>• `5`: 45–49 tuổi &nbsp;&nbsp;• `12`: 80 tuổi trở lên<br>• `6`: 50–54 tuổi | Biến nguy cơ hàng đầu (Tuổi càng cao nguy cơ đột quỵ càng tăng theo hàm mũ). |
| **`RaceEthnicityCategory_*`**| `int64`| Chủng tộc / Dân tộc (One-Hot Encoded). | • `Race_Black only, Non-Hispanic`<br>• `Race_Hispanic`<br>• `Race_Multiracial, Non-Hispanic`<br>• `Race_Other race only, Non-Hispanic`<br>*(Gốc tham chiếu: White only, Non-Hispanic)* | Đo lường chênh lệch dịch tễ học chủng tộc (Health Disparities). |

---

## 3. MA TRẬN ÁNH XẠ BIẾN SỐ VÀO CÁC MÔ HÌNH (METHODOLOGY MAPPING)

| Nhóm Phương pháp | Các biến số tham gia chính | Mục tiêu phân tích |
| :--- | :--- | :--- |
| **Thống kê mô tả** | Tất cả các biến số, trọng tâm: `BMI`, `SleepHours`, `AgeCategory`, `HadStroke` | Xuất bảng đặc trưng mẫu (Table 1), phân phối tần số, vẽ Correlation Heatmap. |
| **Thống kê suy diễn** | • `HadStroke` vs `HighBloodPressure`, `HadHeartAttack`, `HadDiabetes`, `SmokerStatus`<br>• `BMI`, `SleepHours` theo `HadStroke`<br>• `PhysicalHealthDays` theo `AgeCategory` | Kiểm định tính độc lập $\chi^2$, Cramer's V, kiểm định Two-sample T-test và One-Way ANOVA ($p < 0.05$). |
| **Hồi quy Logistic** | Target: `HadStroke`<br>Predictors: `HighBloodPressure`, `HadHeartAttack`, `HadAngina`, `HadDiabetes`, `BMI`, `SmokerStatus`, `AgeCategory`, `Sex` | Tính tỷ số chênh Odds Ratio (OR), khoảng tin cậy 95% CI và kiểm định đa cộng tuyến VIF. |
| **Mô hình SEM** | • *Lối sống:* `SmokerStatus`, `ECigaretteUsage`, `AlcoholDrinkers`, `PhysicalActivities`<br>• *Bệnh tim:* `HighBloodPressure`, `HadHeartAttack`, `HadAngina`, `HadDiabetes`, `BMI`<br>• *Thể trạng:* `GeneralHealth`, `PhysicalHealthDays`<br>• *Outcome:* `HadStroke` | Phân tích nhân tố khẳng định (CFA), ước lượng đường dẫn nhân quả và tác động trung gian (Mediation), đo CFI, RMSEA. |
| **Machine Learning** | Target: `HadStroke`<br>Features: Toàn bộ 41 biến lâm sàng và nhân khẩu học | Huấn luyện Random Forest, XGBoost, LightGBM, CatBoost kết hợp cân bằng mẫu SMOTE; phân tích XAI bằng SHAP/LIME. |

---
*Tài liệu được cập nhật ngày 11/10/2026 bởi Group 02 — STAT3013.*
