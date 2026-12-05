# Đồ án Tiền xử lý Dữ liệu (Data Preprocessing)

Chào mừng đến với cuốn **Jupyter Book** tổng hợp toàn bộ quá trình phân tích thống kê khám phá (EDA), thiết kế pipeline tiền xử lý định lượng, báo cáo đối chiếu phê bình và cả 2 mục `[Nâng cao]` cho Đồ án Tiền xử lý Dữ liệu.

- **Sinh viên thực hiện:** Mã Đức Khải
- **MSSV:** 24127407
- **Repository:** [24127407/preprocessing](https://github.com/24127407/preprocessing)
- **Trang xuất bản (GitHub Pages):** [https://24127407.github.io/preprocessing/](https://24127407.github.io/preprocessing/)

---

## 1. Mục tiêu & Phạm vi Đồ án

Đồ án triển khai có hệ thống các kỹ thuật tiền xử lý dữ liệu kết hợp với kiểm định giả thuyết thống kê, đo lường định lượng và thiết kế pipeline chống rò rỉ dữ liệu (*anti-leakage*) trên hai dạng dữ liệu:

1. **Phần (a) – Dữ liệu dạng bảng (*Adult Census Income*, 32.561 bản ghi × 15 thuộc tính):** Kiểm định phân phối chuẩn (D'Agostino–Pearson), tương quan đa biến (Pearson & Spearman), phân tích cơ chế khuyết thiếu (Little's MCAR test, `missingno`), so sánh 5 chiến lược điền khuyết (+10% MCAR RMSE), 4 nhóm phát hiện ngoại lai (Jaccard & KS test), 4 kỹ thuật chuẩn hóa (Levene's test & Violin plot), 5 kỹ thuật mã hóa biến phân loại (+ VIF), lựa chọn/giảm chiều đặc trưng 3 tầng (ANOVA/Chi2/MI, RF/GB/RFE-CV, PCA/t-SNE/UMAP) và `[Nâng cao]` xử lý mất cân bằng lớp (SMOTE, ADASYN, Random Under-sampling).
2. **Phần (b) – Dữ liệu văn bản (*IMDB Movie Reviews*, 20.000 mẫu phân tầng cân bằng):** Text EDA (Mann–Whitney U, Word Cloud, Top-50, TTR, định luật Zipf), pipeline làm sạch 5 bước, so sánh 4 chiến lược Tokenization (Word, Sentence, Character, Subword BPE), phân tích Stop words (MI & Naive Bayes, bảo toàn từ phủ định), so sánh Stemming vs Lemmatization (Collision Rate & 5-fold CV), vector hóa (BoW, TF-IDF $n \in \{1,2,3\}$, Word2Vec) và `[Nâng cao]` biểu diễn ngữ nghĩa bằng Sentence Transformer (`all-MiniLM-L6-v2`).

---

## 2. Nguyên tắc Triển khai Chuẩn Reproducible

- **Cấu trúc 3 phần bắt buộc cho mọi kỹ thuật:** (1) Lý thuyết & công thức toán học (LaTeX) $\rightarrow$ (2) Mã nguồn Python sạch, gán toàn bộ chỉ số số học vào biến rõ ràng $\rightarrow$ (3) Phân tích kết quả thực nghiệm & nhận xét phê bình.
- **Chống rò rỉ dữ liệu (Anti-Leakage):** Mọi bộ biến đổi học tham số (Imputer, Scaler, Target Encoder CV, Tokenizer BPE, Vectorizer, Word2Vec, SMOTE/ADASYN/RUS) đều chỉ `fit` trên tập `Train` sau khi tách `Train / Test` phân tầng ($80/20$, `random_state=42`).
- **Tái sản xuất 100%:** Dữ liệu gốc được tải tự động từ Hugging Face thông qua `src/prepare_data.py` và các phiên bản thư viện được khóa chặt trong `requirements.txt`.

---

## 3. Tóm tắt các Phát hiện Định lượng Nổi bật

- **Dữ liệu bảng (Adult Census Income):**
  - Toàn bộ 6/6 thuộc tính số đều phi chuẩn; `education` $\leftrightarrow$ `education.num` dư thừa 1–1 tuyệt đối; Little's MCAR test bác bỏ hoàn toàn MCAR ($d^2 = 1180.50, \text{df}=24, p = 3.51 \times 10^{-234}$).
  - **MICE** đạt RMSE điền khuyết thấp nhất (`1.0195`); **Binary Encoding** giảm 62% số chiều so với One-Hot (`31` vs `81`, hạ Max VIF từ `105.85`); **Random Under-sampling** đạt F1 lớp `>50K` cao nhất trên cả Logistic Regression (`0.6651`) và Random Forest (`0.6766`, AUC-ROC `0.9109`), vượt SMOTE và ADASYN.
- **Dữ liệu văn bản (IMDB Movie Reviews):**
  - Văn bản tuân thủ chặt định luật Zipf ($R^2 = 0.9752, \alpha = 1.6001$); làm sạch 5 bước cắt giảm **69.68%** từ vựng nhiễu (bao gồm thẻ HTML `br`, giữ nguyên viết tắt `don't`/`wasn't`); **Subword BPE** giảm 83.9% từ vựng so với Word-level và đưa OOV về đúng `0.00%`.
  - Lọc stop words **giữ lại từ phủ định** cho Naive Bayes F1 cao nhất (`0.8588`); **`all-MiniLM-L6-v2`** đạt **K-Means Silhouette gấp 9 lần TF-IDF** (`0.0637` vs `0.0071`), trong khi **TF-IDF (1–2 gram) + Linear SVM** đạt F1 phân loại cao hơn (`0.8465` vs `0.8152`) do đọc trọn review dài vượt ngưỡng 256 tokens.

---

## 4. Cấu trúc các Chương

| Chương | Tập tin nguồn | Nội dung trọng tâm |
| :--- | :--- | :--- |
| **Chương 1** | `01_EDA_tabular.ipynb` | Phần (a): Khám phá dữ liệu bảng, kiểm định phân phối, tương quan đa biến & phân tích cơ chế thiếu dữ liệu. |
| **Chương 2** | `02_preprocessing_tabular.ipynb` | Phần (a): Pipeline tiền xử lý dữ liệu bảng (Imputation, Outlier, Scaling, Encoding, Feature Selection/Reduction) & `[Nâng cao]` Imbalanced Learning. |
| **Chương 3** | `06_text_preprocessing.ipynb` | Phần (b): Text EDA, Zipf, làm sạch, 4 chiến lược Tokenization, Stop words, Stem/Lemma, Vectorization & `[Nâng cao]` Sentence Transformer. |
| **Chương 4** | `report.md` | Báo cáo tổng hợp, bảng đối chiếu định lượng đa chiều, phân tích đánh đổi (*trade-offs*) và kết luận kiến trúc. |
