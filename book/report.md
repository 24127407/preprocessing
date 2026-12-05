# Chương 4: Báo cáo Tổng hợp, Phân tích Phê bình & Thảo luận Đánh đổi

Chương này tổng hợp có hệ thống toàn bộ kết quả định lượng từ **Phần (a) – Dữ liệu dạng bảng** (*Adult Census Income*, 32.561 bản ghi) và **Phần (b) – Dữ liệu văn bản** (*IMDB Movie Reviews*, 20.000 mẫu phân tầng), đối chiếu đa chiều giữa các kỹ thuật tiền xử lý, giải thích nguyên nhân thống kê đằng sau các phát hiện thực nghiệm (bao gồm những kết quả *trái trực giác* so với lý thuyết thông thường) và rút ra các nguyên tắc thiết kế pipeline tái sản xuất, chống rò rỉ dữ liệu.

---

## 1. Tổng hợp & Phân tích Phê bình Phần (a) – Dữ liệu Dạng bảng

### 1.1. Chẩn đoán thống kê ban đầu (EDA – Chương 1)
Toàn bộ các quyết định thiết kế pipeline ở Chương 2 đều xuất phát từ bằng chứng kiểm định thống kê ở Chương 1:

| Hạng mục chẩn đoán | Kiểm định / Thước đo | Kết quả thực nghiệm | Hệ quả thiết kế Pipeline |
| :--- | :--- | :--- | :--- |
| **Phân phối 6 biến số** | D'Agostino–Pearson ($n = 32{,}561$) | **0/6 chuẩn** ($p \ll 0.05$); `capital.gain` Skew = `11.95`, Kurt = `154.78` | Tránh giả định chuẩn; ưu tiên Quantile/Z-score có kiểm định |
| **Tương quan đa biến** | Pearson & Spearman | **0 cặp số** có $\|r\| > 0.9$ ($\max\|r\| = 0.148$, $\max\|\rho\| = 0.167$) | Không có đa cộng tuyến tuyến tính giữa 6 biến số |
| **Dư thừa cấu trúc** | Ánh xạ chéo phân loại–số | `education` $\leftrightarrow$ `education.num` **tương ứng 1–1 tuyệt đối** | Loại bỏ `education` tránh $\text{VIF} = \infty$ khi mã hóa |
| **Cơ chế khuyết thiếu** | Little's MCAR Test ($J = 5, p = 6$) | $d^2 = 1180.50$, $\text{df} = 24$, $p = 3.51 \times 10^{-234}$ | **Bác bỏ MCAR**; chứng minh **MAR** (`workclass`/`occupation` trùng khớp 100%) + **MNAR** (`native.country`) |
| **Mất cân bằng lớp** | Tỷ lệ nhãn `income` | `<=50K`: `75.92%` vs `>50K`: `24.08%` (`3.15 : 1`) | Đánh giá bằng F1-macro, Precision/Recall lớp thiểu số & AUC-ROC |

### 1.2. Đối chiếu định lượng 6 khối kỹ thuật tiền xử lý (Chương 2)

#### (1) Điền khuyết có kiểm soát (+10% MCAR nhân tạo)
| Xếp hạng | Chiến lược điền khuyết | Standardized RMSE | Nhận xét thống kê |
| :---: | :--- | :---: | :--- |
| **1** | **MICE (`IterativeImputer`)** | **1.0195** | Tốt nhất nhờ hồi quy lặp đa biến khai thác tương quan đồng thời giữa các cột |
| 2 | Mean | 1.0284 | Ổn định, tối ưu sai số bình phương khi tương quan tuyến tính yếu |
| 3 | Median | 1.0376 | Kháng ngoại lai nhưng lệch so với kỳ vọng trung bình trên biến zero-inflated |
| 4 | k-NN ($k = 10$) | 1.0478 | Giảm phương sai so với $k=3, 5$ nhưng chi phí $O(N^2)$ cao |
| 5 | Mode (Most Frequent) | 1.0524 | Không tối ưu cho biến liên tục; phù hợp cho biến phân loại |
| 6 | k-NN ($k = 5$) | 1.0912 | Phương sai nội suy tăng khi $k$ giảm |
| 7 | k-NN ($k = 3$) | 1.1595 | Kém nhất do phương sai cao trong không gian 6 chiều có ngoại lai cực trị |

> **Phân tích phê bình:** Một phát hiện thú vị là **k-NN ($k=3, 5$) có RMSE kém hơn cả Mean đơn giản**. Nguyên nhân đến từ Chương 1: 6 biến số có tương quan cặp rất yếu ($\max |r| = 0.148$) kèm ngoại lai cực đại ở `capital.gain`, khiến khoảng cách Euclidean giữa các điểm kém tin cậy khi chỉ lấy 3–5 láng giềng. Trong pipeline thực tế, vì 3 cột khuyết tự nhiên (`workclass`, `occupation`, `native.country`) đều là biến phân loại theo cơ chế **MAR**, ta kết hợp **Mode Imputation** (fit trên Train) cùng biến cờ nhị phân **`is_workclass_missing`** để không đánh mất tín hiệu dự báo từ chính việc khuyết dữ liệu.

#### (2) Phát hiện ngoại lai (4 nhóm phương pháp + Jaccard + KS Test)
| Phương pháp | Tỷ lệ ngoại lai (%) | Tỷ lệ `>50K` trong ngoại lai (%) | Số biến dịch chuyển trên KS ($p < 0.05$) |
| :--- | :---: | :---: | :---: |
| IQR ($1.5 \times \text{IQR}$) | 41.66% | 28.54% | **6 / 6** (méo phân phối nặng) |
| Z-score ($\|z\| > 3$) | 8.46% | 44.09% | 1 / 6 (`capital.loss`) |
| Isolation Forest ($c = 0.01 / 0.05 / 0.10$) | 1.00% / 5.00% / 10.00% | **75.00% / 56.00% / 47.90%** | 1 / 6 (ở $c = 0.05$) |
| LOF ($k = 10 / 20 / 50$) | 5.00% | 23.60% / 29.00% / 38.40% | 0 / 6 (ở $k = 20$) |
| DBSCAN | 1.21% | **53.72%** | 0 / 6 |

> **Phân tích phê bình:**
> 1. **Cạm bẫy IQR trên biến Zero-Inflated:** Vì `capital.gain` và `capital.loss` có $Q_1 = Q_3 = 0 \Rightarrow \text{IQR} = 0$, quy tắc IQR đánh dấu sai **41.66%** tập dữ liệu và phá vỡ phân phối 6/6 thuộc tính trên kiểm định KS.
> 2. **Ngoại lai $\ne$ Nhiễu:** Nhóm ngoại lai của Isolation Forest ($c=0.01$) có tỷ lệ `>50K` lên tới **75.00%** (gấp hơn 3 lần trung bình `24.09%`). Xóa ngoại lai một cách cơ học sẽ tiêu diệt chính tín hiệu phân biệt mạnh nhất của lớp thiểu số.

#### (3) Chuẩn hóa (Levene's Test) & Mã hóa biến phân loại (VIF)
- **Chuẩn hóa:** `RobustScaler` bộc lộ điểm yếu tương tự IQR khi $\text{IQR} = 0$ trên `capital.gain` (phương sai bùng nổ lên $9.32 \times 10^6$). `StandardScaler` đưa phương sai 6 biến về đúng `1.0000` (`Std of Variances = 0`), còn `QuantileTransformer (normal)` hạ thống kê Levene giữa các thuộc tính xuống `606.55` (giảm mạnh so với Min-Max `9458.66`) và khử lệch nặng hiệu quả.
- **Mã hóa & VIF:**

| Phương pháp mã hóa | Số đặc trưng | Mean VIF | Median VIF | Max VIF | Số cột VIF > 5 / > 10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| One-Hot (`drop='first'`) | **81** | 5.67 | 2.25 | **105.85** | **15 / 8** |
| Binary Encoding | **31** (-62%) | 2.74 | 1.71 | $\infty^*$ | 4 / 4 |
| Target Encoding (5-Fold CV) | **13** | 3.60 | 1.14 | 17.33 | 2 / 2 (`marital.status_te`, `relationship_te`) |
| Frequency Encoding | **13** | 1.27 | 1.13 | 2.25 | **0 / 0** |
| Ordinal Encoding | **13** | 1.14 | 1.04 | 1.67 | **0 / 0** |

*\*Trong Binary Encoding, 2 cột bit của biến nhị phân 2 mức (`sex`) tạo đa cộng tuyến hoàn hảo và dễ dàng loại bỏ; đối với biến high-cardinality `native.country` (41 quốc gia), Binary Encoding nén hiệu quả từ 40 cột One-Hot xuống chỉ còn 6 bit.*

#### (4) Lựa chọn & Giảm chiều 3 tầng + `[Nâng cao]` Mất cân bằng lớp
- **Lựa chọn & Giảm chiều:** ANOVA F-test chứng minh `fnlwgt` hoàn toàn không có ý nghĩa thống kê ($F = 1.19, p = 0.276 > 0.05$). Chi-square contingency test khẳng định `relationship` ($\chi^2 = 5422.08$, Cramér's $V = 0.4564$) và `marital.status` ($\chi^2 = 5249.45$, $V = 0.4491$) là biến phân loại mạnh nhất. Khi đặt `SmoothedTargetEncoder` bên trong `Pipeline` từng fold CV chống *nested leakage*, **RFE-CV** chọn tối ưu **$k^* = 12$ đặc trưng** (**5-Fold CV F1 = `0.6539`**). Về giảm chiều, **PCA** cần **11 PC** để giữ $\ge 90\%$ phương sai (`12 PC` cho $\ge 95\%$); **t-SNE** và **UMAP** bóc tách cụm phi tuyến rõ hơn hẳn PCA 2D (`31.12%` phương sai).
- **`[Nâng cao]` Imbalanced Learning (đánh giá trên Tập Test gốc 6.508 mẫu chưa tái cân bằng):**

| Mô hình | Chiến lược Resampling (chỉ trên Train) | Cỡ Train | Precision (`>50K`) | Recall (`>50K`) | F1-macro | F1 (`>50K`) | AUC-ROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | Baseline (No Resampling) | 26.029 | **0.7250** | 0.5816 | **0.7736** | 0.6454 | 0.8967 |
| | **Random Under-sampling (RUS)** | **12.542** | 0.5606 | 0.8176 | 0.7621 | **0.6651** | **0.8972** |
| | SMOTE | 39.516 | 0.5598 | 0.8087 | 0.7602 | 0.6616 | 0.8965 |
| | ADASYN | 39.116 | 0.5215 | **0.8737** | 0.7441 | 0.6532 | 0.8949 |
| **Random Forest** | **Baseline (No Resampling)** | 26.029 | **0.7837** | 0.5823 | **0.7900** | 0.6681 | **0.9126** |
| | **Random Under-sampling (RUS)** | **12.542** | 0.5605 | 0.8533 | 0.7677 | **0.6766** | 0.9109 |
| | SMOTE | 39.516 | 0.4956 | 0.8999 | 0.7270 | 0.6392 | 0.8907 |
| | ADASYN | 39.116 | 0.4731 | **0.9101** | 0.7087 | 0.6226 | 0.8707 |

> **Phân tích phê bình sâu sắc:** Trái với định kiến phổ biến rằng SMOTE/ADASYN luôn tốt hơn Under-sampling, trên **cả Logistic Regression lẫn Random Forest**, **Random Under-sampling (RUS)** đều đạt **F1 lớp `>50K` cao nhất (`0.6651` trên LR và `0.6766` trên RF)** và **AUC-ROC vượt trội SMOTE/ADASYN (`0.8972` trên LR và `0.9109` trên RF)** với thời gian huấn luyện giảm 3 lần. Nguyên nhân là tỷ lệ mất cân bằng ở đây chỉ ở mức trung bình (`3.15:1`) và số lượng mẫu lớp thiểu số thật đã rất lớn (>6.200 dòng); việc nội suy tuyến tính của SMOTE/ADASYN trên các đặc trưng đã Target-Encode và biến zero-inflated (`capital.gain`) sinh ra các mẫu tổng hợp phi thực tế ở vùng biên chồng lấp, làm suy giảm Precision nặng hơn RUS.

---

## 2. Tổng hợp & Phân tích Phê bình Phần (b) – Dữ liệu Văn bản

### 2.1. Chẩn đoán Text EDA, Zipf & Làm sạch 5 bước (Chương 3)
- **Độ dài văn bản (Mann–Whitney U):** Không có khác biệt ý nghĩa thống kê giữa `Negative` và `Positive` ở $\alpha = 0.05$ (số từ: $p = 0.0712$; số ký tự: $p = 0.2646$) $\rightarrow$ độ dài không phải đặc trưng phân loại cảm xúc.
- **Định luật Zipf & TTR:** Toàn bộ `68.388` từ tuân thủ chặt đường tuyến tính log-log với **$R^2 = 0.9752$** và $\alpha = 1.6001$; `Positive` có từ vựng phong phú hơn nhẹ (`51.457` vs `48.806` types).
- **Pipeline làm sạch 5 bước:** Xóa thẻ HTML (`br` từng đứng hạng 6 và hạng 8 trong dữ liệu thô!), URL, ký tự đặc biệt và chuẩn hóa khoảng trắng (giữ dấu nháy đơn nội từ `don't`, `wasn't`) giúp cắt giảm **69.68% kích thước từ vựng nhiễu** (`244.628` $\rightarrow$ `74.171` từ).

### 2.2. Đối chiếu Tokenization, Stop words & Chuẩn hóa gốc từ

| Kỹ thuật | Biến thể | Vocab Size | Chỉ số cốt lõi | Hiệu năng / Nhận xét |
| :--- | :--- | :---: | :---: | :--- |
| **Tokenization** | Word-level (NLTK) | 62.247 | OOV = `0.84%` | Chuỗi gọn (`235.8` tokens) nhưng vẫn còn OOV |
| | Sentence-level (NLTK) | 191.166 | OOV = `96.46%` | Không tái sử dụng được làm đơn vị từ vựng |
| | Character-level | 28 | OOV = `0.00%` | Chuỗi phình gấp 5.3× (`1.259.4` tokens) |
| | **Subword BPE (HF, $V=10\text{k}$)** | **10.000** | **OOV = `0.00%`** | Giảm 83.9% vocab so với Word, chuỗi chỉ tăng 12.1% (`264.3`) |
| **Stop words** | Giữ nguyên | 67.118 | Mean MI = `0.000798` | NB F1 = `0.8490` (Acc `0.8510`) |
| | NLTK mặc định | 66.926 | Mean MI = `0.000729` | NB F1 = `0.8571` — **phá vỡ câu phủ định** (`not good` $\rightarrow$ `good`) |
| | **Tùy chỉnh (Giữ phủ định)** | 66.961 | Mean MI = `0.000742` | **NB F1 = `0.8588` (Acc `0.8598`) — cao nhất!** |
| **Stem / Lemma** | Không chuẩn hóa (Base) | 66.961 | Collision = `0.00%` | **LR 5-Fold CV F1 = `0.8817 ± 0.0031`** |
| | **WordNet Lemmatizer** | 60.413 | **Collision = `9.78%`** | **LR 5-Fold CV F1 = `0.8801 ± 0.0026`** (mặc định `pos='n'`, ít mất nghĩa) |
| | Snowball Stemmer | 41.893 | Collision = `37.44%` | LR 5-Fold CV F1 = `0.8758 ± 0.0040` (*over-stemming*) |
| | Porter Stemmer | 47.252 | Collision = `29.43%` | LR 5-Fold CV F1 = `0.8749 ± 0.0034` (*over-stemming*) |

### 2.3. Đối chiếu Không gian Biểu diễn & `[Nâng cao]` Sentence Transformer (`all-MiniLM-L6-v2`)

| Giai đoạn đánh giá | Biểu diễn văn bản | Số chiều | Sparsity (%) | Silhouette Score | Cosine Gap / Linear SVM F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Truyền thống** *(Test 1.600 mẫu)* | BoW (1-gram) | 20.000 | 99.521% | 0.0063 *(True)* | Cosine Gap = `+0.0056` |
| | TF-IDF (1-gram) | 20.000 | 99.521% | 0.0027 *(True)* | Cosine Gap = `+0.0028` |
| | TF-IDF (1–2 gram) | 25.000 | 99.546% | 0.0022 *(True)* | Cosine Gap = `+0.0023` |
| | TF-IDF (1–3 gram) | 25.000 | 99.545% | 0.0022 *(True)* | Cosine Gap = `+0.0023` |
| | **Word2Vec (100d, Train)** | **100** | **0.000%** | **0.0749** *(True)* | **Cosine Gap = `+0.0299`** |
| **`[Nâng cao]`** *(2.400 Tr / 600 Te)* | **TF-IDF (1–2 gram)** | 20.000 | 98.963% | `0.0071` *(K-Means)* / `0.0027` *(True)* | **Linear SVM F1 = `0.8465`** (Acc `0.8417`) |
| | **Sentence Transformer (`all-MiniLM-L6-v2`)** | **384** | **0.000%** | **`0.0637`** *(K-Means, **9×**)* / **`0.0190`** *(True, **7×**)* | Linear SVM F1 = `0.8152` (Acc `0.8133`) |

> **Phân tích phê bình sâu sắc (TF-IDF vs `all-MiniLM-L6-v2`):**
> - **Phân cụm không giám sát (Clustering):** `all-MiniLM-L6-v2` vượt trội **9 lần về K-Means Silhouette (`0.0637` vs `0.0071`)** và **7 lần về True-Label Silhouette (`0.0190` vs `0.0027`)** vì ánh xạ các câu đồng nghĩa vào cùng lân cận trong không gian dày đặc 384 chiều, thay vì trực giao hóa mọi từ khác mặt chữ như TF-IDF.
> - **Phân loại có giám sát (Linear SVM) trên văn bản dài:** Khi giữ đúng các từ phủ định viết tắt (`don't`, `wasn't`), `all-MiniLM-L6-v2` đạt `F1 = 0.8152`, nhưng TF-IDF (1–2 gram) vẫn nhỉnh hơn (`0.8465`) do hai nguyên nhân kỹ thuật rõ ràng: (1) `all-MiniLM-L6-v2` bị giới hạn ngữ cảnh **`max_seq_length = 256 tokens`**, cắt mất đoạn kết luận của các review IMDB dài (>256 từ); và (2) mô hình MiniLM được huấn luyện tối ưu độ tương đồng *chủ đề ngữ nghĩa* (nên 2 review cùng chủ đề phim kinh dị nhưng trái chiều cảm xúc vẫn có thể ở gần nhau), trong khi Linear SVM trên 20.000 n-gram TF-IDF đọc trọn 100% văn bản và gán trọng số trực tiếp vào từ/cụm phân cực cảm xúc.

---

## 3. Tổng kết Đánh đổi (Trade-offs), Anti-Leakage & Khuyến nghị Kiến trúc

### 3.1. Bốn đánh đổi cốt lõi rút ra từ đồ án
1. **Độ chính xác dự báo vs Khả năng diễn giải & Chi phí tính toán:** Trong dữ liệu bảng, MICE đạt RMSE điền khuyết tốt nhất nhưng nặng hơn Mean/Median; Target Encoding (13 chiều) và Binary Encoding (31 chiều) giảm mạnh số chiều so với One-Hot (81 chiều) nhưng đòi hỏi thiết kế Out-of-Fold CV chặt chẽ. Trong văn bản, TF-IDF chạy tính bằng giây trên CPU và đọc trọn văn bản dài, trong khi Sentence Transformer tốn tài nguyên hơn gấp hàng chục lần nhưng vượt trội về phân cụm ngữ nghĩa.
2. **Bảo toàn thông tin vs Loại nhiễu:** Xóa ngoại lai theo IQR làm mất 41.66% dữ liệu và đánh mất lớp `>50K`; xóa stop words mặc định làm mất từ phủ định; Stemming mạnh (Snowball, collision 37.44%) làm mất sắc thái từ. Mọi bước "làm sạch" đều phải được **kiểm chứng định lượng** trên tập kiểm định thay vì áp dụng theo thói quen.
3. **Precision vs Recall trong dữ liệu mất cân bằng:** Resampling (SMOTE, ADASYN, RUS) luôn dịch chuyển ranh giới quyết định theo hướng tăng Recall và giảm Precision. Việc lựa chọn phụ thuộc trực tiếp vào chi phí sai số nghiệp vụ (False Negative vs False Positive), và không phải lúc nào oversampling tổng hợp cũng thắng under-sampling hay hiệu chỉnh ngưỡng (*threshold tuning*).
4. **Tính thưa (Sparsity) vs Độ dài ngữ cảnh:** Không gian thưa (BoW/TF-IDF, sparsity > 99.5%) không bị giới hạn chiều dài tài liệu nhưng mù ngữ nghĩa đồng nghĩa; không gian dày đặc (MiniLM, sparsity 0%) hiểu ngữ nghĩa sâu nhưng chịu trần độ dài token (trừ khi áp dụng *chunking + pooling*).

### 3.2. Nguyên tắc Anti-Leakage đã kiểm chứng xuyên suốt cả 2 phần
Trong toàn bộ đồ án, ranh giới `Train / Test` phân tầng ($80/20$, `random_state=42`) được thiết lập **trước mọi bước học tham số**:
- **Dữ liệu bảng:** `SimpleImputer`, `StandardScaler`/`QuantileTransformer`, `TargetEncoder` (dùng Out-of-Fold Stratified 5-Fold CV bên trong `Train`), `PCA`, `RFECV` và toàn bộ `SMOTE`/`ADASYN`/`RUS` đều chỉ `fit` trên `Train`; đánh giá cuối cùng luôn thực hiện trên tập `Test` gốc chưa tái cân bằng.
- **Dữ liệu văn bản:** Từ điển `Word-level`, `Subword BPE`, `CountVectorizer`, `TfidfVectorizer` và mô hình `Word2Vec` đều chỉ huấn luyện trên `X_train`, đảm bảo tỷ lệ OOV và hiệu năng Naive Bayes / Logistic Regression / Linear SVM trên `X_test` phản ánh đúng năng lực tổng quát hóa thực tế.

### 3.3. Kiến trúc Pipeline đề xuất cho triển khai thực tế
- **Pipeline tối ưu cho Adult Census Income (Tabular):** Loại trùng lặp & bỏ `education` dư thừa $\rightarrow$ Chia `Train/Test` phân tầng $\rightarrow$ Điền khuyết phân loại bằng Mode + cờ `is_workclass_missing` $\rightarrow$ Giữ nguyên ngoại lai hợp lệ $\rightarrow$ Chuẩn hóa `StandardScaler` / `QuantileTransformer(normal)` $\rightarrow$ Mã hóa `Target Encoding (5-Fold CV)` hoặc `Hybrid (One-Hot + Binary cho native.country)` $\rightarrow$ Chọn đặc trưng loại `fnlwgt` $\rightarrow$ Xử lý mất cân bằng bằng **Random Under-sampling** (nếu ưu tiên F1 lớp `>50K`) hoặc **Baseline + Threshold Tuning** (nếu ưu tiên Precision & xác suất hiệu chỉnh).
- **Pipeline tối ưu cho IMDB Movie Reviews (Text):** Chia `Train/Test` phân tầng $\rightarrow$ Làm sạch 5 bước (bắt buộc xóa HTML `<br />`) $\rightarrow$ Lọc stop words **giữ lại từ phủ định** $\rightarrow$ Dùng **WordNet Lemmatizer** (hoặc giữ nguyên từ sạch khi cỡ mẫu lớn) $\rightarrow$ Chọn **TF-IDF (1–2 gram) + Linear SVM** cho phân loại cảm xúc văn bản dài trên CPU, hoặc **Subword BPE / Sentence Transformer (`all-MiniLM-L6-v2` kết hợp chunking cho văn bản > 256 tokens)** cho bài toán phân cụm & tìm kiếm ngữ nghĩa.
