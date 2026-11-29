# Báo Cáo Thực Nghiệm Prototype & Đối Chiếu Thuyết Minh Đề Tài NCKH

- **Tên đề tài:** Nghiên cứu kỹ thuật chưng cất tri thức trong phát hiện email lừa đảo (theo `proposal.docx`)
- **Notebook thực nghiệm:** `test.ipynb`
- **Tập dữ liệu chạy thử:** `meajor_cleaned_preprocessed.csv` (182.27 MB — nguồn TREC 2005, 2006, 2007)
- **Môi trường chạy:** NVIDIA GeForce RTX 4050 Laptop GPU, PyTorch 2.6.0+cu124 (`fp16`)
- **Mục tiêu báo cáo:** Tổng hợp kết quả chạy thử nghiệm pipeline KD cơ bản (`A0` và `A1`), đối chiếu trực tiếp với các cam kết trong `proposal.docx`, chỉ rõ điểm đã đúng hướng, điểm còn lệch và đề xuất kế hoạch hành động tiếp theo cho từng thành viên trong nhóm.

---

## 1. Tóm tắt thiết lập thực nghiệm hiện tại (`test.ipynb`)

### 1.1. Dữ liệu chạy thử (`meajor_cleaned_preprocessed.csv`)
- **Kích thước ban đầu:** `108,685` email, `20` cột (`subject`, `body`, `urls`, `language`, `source`, `label`, ...).
- **Phân bố theo nguồn (`source`):**
  | Nguồn | Benign (`0`) | Phishing/Spam (`1`) | Tổng |
  | :--- | ---: | ---: | ---: |
  | `trec5` (TREC 2005) | 29,929 | 19,654 | 49,583 |
  | `trec6` (TREC 2006) | 11,208 | 3,797 | 15,005 |
  | `trec7` (TREC 2007) | 19,513 | 24,583 | 44,096 |
  | Thiếu nhãn (`NA`) | — | — | 1 |
  | **Tổng cộng** | **60,650** | **48,034** | **108,685** |
- **Ngôn ngữ chính:** Tiếng Anh (`en`: 82,175; `en;en`: 21,250), một lượng nhỏ tiếng Nga (`ru`: 827), Nhật (`ja`: 602), Đức (`de`: 383)...
- **Tiền xử lý & chia tập:**
  - Ghép `Subject` + `Body` (`MAX_LENGTH = 256` tokens).
  - Loại dòng thiếu dữ liệu (`1,455` dòng thiếu `subject`, `1` dòng thiếu `body`, `1` dòng thiếu `label`) → `107,228` dòng.
  - Lọc trùng lặp trước khi chia tập → còn **`103,506`** email duy nhất.
  - Chia phân tầng 70 / 15 / 15: **Train = `72,454`**, **Val = `15,526`**, **Test = `15,526`** (`0` mẫu trùng giữa Train và Test).

### 1.2. Cấu hình mô hình & huấn luyện
- **Teacher (prototype):** `distilbert-base-uncased` (~66.96M tham số).
- **Student (prototype):** `prajjwal1/bert-tiny` (~4.39M tham số, dùng chung bộ từ vựng WordPiece).
- **Siêu tham số chung:** `EPOCHS = 2`, `TRAIN_BATCH_SIZE = 16`, `EVAL_BATCH_SIZE = 32`, `LEARNING_RATE = 2e-5`, `fp16 = True`, `RANDOM_SEED = 42` (1 seed).
- **Cấu hình KD (`A1`):** Nhiệt độ `T = 4.0`, trọng số Soft Loss `ALPHA = 0.7`, Hard Loss `0.3`.

---

## 2. Kết quả thực nghiệm trên tập Test (`15,526` mẫu)

### 2.1. Bảng so sánh tổng hợp

| Mô hình (Tương ứng thuyết minh) | Thời gian train | F1 (Phishing) | Recall | Precision | Accuracy | Số tham số | Dung lượng | Tỷ lệ nén | GPU Latency | Tăng tốc (GPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Teacher** (`DistilBERT`) | 19 phút 20s | **0.9896** | **0.9884** | **0.9908** | **0.9907** | 66.96M | 255.42 MB | 1.00x | 5.14 ms | 1.00x |
| **Student Baseline — `A0`** (`BERT-tiny`, nhãn cứng) | 1 phút 55s | **0.9657** | 0.9638 | 0.9677 | 0.9693 | 4.39M | 16.74 MB | **15.27x** | 2.55 ms | **2.02x** |
| **Student KD — `A1`** (`BERT-tiny` + Soft Prob) | 6 phút 35s | **0.9642** | 0.9629 | 0.9654 | 0.9679 | 4.39M | 16.74 MB | **15.27x** | 2.46 ms | **2.09x** |

### 2.2. Ma trận nhầm lẫn (Confusion Matrix) của `Student KD (A1)`

| | Dự đoán: Benign (0) | Dự đoán: Phishing (1) | Tổng thực tế |
| :--- | :---: | :---: | :---: |
| **Thực tế: Benign (0)** | **8,328** (TN) | 240 (FP) | 8,568 |
| **Thực tế: Phishing (1)** | 258 (FN) | **6,700** (TP) | 6,958 |

- **Tỷ lệ cảnh báo nhầm (FPR):** `240 / 8,568 ≈ 2.80%`
- **Tỷ lệ bỏ sót email lừa đảo (FNR):** `258 / 6,958 ≈ 3.71%`

### 2.3. Thử nghiệm suy luận nhanh (Inference Demo)
- **Email Phishing trong tập Test (In-distribution):** Dự đoán `PHISHING` (`99.99%`).
- **Email Phishing tiếng Anh tự viết (Out-of-distribution):** Dự đoán `PHISHING` (`99.98%`) — cải thiện rõ rệt so với khi huấn luyện trên `ferb.csv` (trước đây từng đoán sai thành `BENIGN`).
- **Email Phishing tiếng Việt:** Dự đoán `PHISHING` (`99.96%`), nhưng nhiều khả năng do lỗi bảng mã/ký tự lạ trong dữ liệu TREC (xem phân tích Mục 4.2).

---

## 3. Đối chiếu với `proposal.docx`: Những gì ĐÃ ĐÚNG HƯỚNG

Ở giai đoạn **prototype làm quen quy trình**, nhóm đã làm tốt các điểm sau:
1. **Khởi động đúng cấu trúc đối chứng cơ bản (`A0` và `A1`):** Đã cài đặt thành công `A0` (học nhãn cứng) và `A1` (học nhãn cứng + KL Divergence với `T`, `α`), đúng công thức trong Mục 15.2 (Nội dung 3) của `proposal.docx`.
2. **Đúng kỷ luật thực nghiệm:** Ghép `subject + body`, lọc trùng trước khi chia tập `70/15/15`, cố định seed, tách riêng `val`/`test`, đo đầy đủ `Precision`, `Recall`, `F1` lớp phishing, `Confusion Matrix`, `FPR`, `FNR`, số tham số, dung lượng và latency trên cùng thiết bị.
3. **Thử nghiệm tài nguyên sớm trên phần cứng sẵn có (RTX 4050):** Giúp nhóm nắm rõ tốc độ huấn luyện (~19 phút cho 66M tham số / 72k mẫu) và hiệu quả nén (`15.27x`, nhanh hơn `~2.1x` trên GPU).

---

## 4. Những điểm LỆCH / CẦN ĐIỀU CHỈNH SỚM so với `proposal.docx`

Nếu tiếp tục phát triển thẳng từ `test.ipynb` mà không điều chỉnh, nhóm sẽ **lệch khỏi 4 yêu cầu cốt lõi** đã cam kết trong thuyết minh:

### 4.1. Kiến trúc mô hình chưa đáp ứng phần cốt lõi của đề tài (Chưng cất lời giải thích `A2–A4`)
- **Cam kết trong `proposal.docx`:** Dùng **LLM trọng số mở** làm Teacher để sinh **xác suất 2 lớp + lời giải thích ngắn kèm bằng chứng trong email**, và dùng **Student gọn nhẹ hỗ trợ cả phân loại lẫn sinh văn bản** để so sánh đủ 5 cấu hình **`A0–A4`** (theo hướng *Distilling Step-by-Step*, Hsieh et al., 2023).
- **Thực tế hiện tại:** `distilbert-base-uncased` và `prajjwal1/bert-tiny` đều là kiến trúc **Encoder-only** (chỉ phân loại, không sinh được văn bản giải thích), nên **không thể chạy `A2`, `A3`, `A4`**.
- **Giải pháp:**
  - **Teacher:** Chuyển sang LLM trọng số mở (gợi ý: `Qwen2.5-7B-Instruct` hoặc `Llama-3.1-8B-Instruct`, chạy 4-bit trên Colab/Kaggle/GPU trường).
  - **Student:** Chuyển sang mô hình gọn nhẹ **sinh được văn bản** — lựa chọn sát nhất với tài liệu gốc *Distilling Step-by-Step* là **`google/flan-t5-small`** (~77M) hoặc **`flan-t5-base`**, hoặc SLM Decoder nhỏ như **`Qwen2.5-0.5B`** — để dùng **cùng 1 kiến trúc Student** cho cả `A0–A4`.

### 4.2. Nguồn dữ liệu `meajor_cleaned_preprocessed.csv` vi phạm nguyên tắc "không đồng nhất Spam với Phishing"
- **Cam kết trong `proposal.docx` (Nội dung 1):** *"chuẩn hóa nhãn phishing/hợp lệ, **không đồng nhất nhãn spam với phishing**"* và thiết lập thêm **tập kiểm tra khác nguồn** + **tập email do AI tạo sinh**.
- **Thực tế hiện tại:**
  - `meajor_cleaned_preprocessed.csv` gồm `trec5`, `trec6`, `trec7` — nguyên gốc là tập **Spam/Ham**, không thuần Phishing.
  - Dữ liệu chứa thẻ ẩn danh/lỗi bảng mã lệch mạnh theo nhãn (`[NAME]`/`[ORGANIZATION]` ở `89.0%` Benign vs `63.3%` Phishing; `<|SIMBOL|>`/`<|EMOJI|>` ở `50.1%` Phishing vs `38.7%` Benign + chuỗi lỗi font mojibake), dễ gây *shortcut learning*.
  - Ngoài ra, `dropna()` ở Bước 3 đã xóa mất `1,455` email chỉ vì thiếu `subject` (nên sửa thành `fillna("")` cho `subject`).
- **Giải pháp:**
  - Chọn ít nhất **2 nguồn dữ liệu thuần Phishing + Hợp lệ** (ví dụ: Nazario, Nigerian Fraud / Phishing Corpus kết hợp Enron-ham đã làm sạch, không gộp spam quảng cáo của TREC).
  - **Giữ lại `ferb.csv`** (email do AI tạo sinh) để làm **tập đánh giá email AI / khác nguồn** đúng như thuyết minh yêu cầu!
  - Bổ sung bước **lọc gần trùng (near-duplicate)** và **nhóm theo email gốc** trước khi chia tập.

### 4.3. Tại sao `Student KD (A1)` (`0.9642`) lại hơi thấp hơn `Student Baseline (A0)` (`0.9657`)?
- **Chưa hội tụ:** `Validation Loss` của `Student KD` giảm mạnh từ `0.4578` (Epoch 1) xuống `0.3435` (Epoch 2) → 2 epochs với `lr=2e-5` là quá ít khi học kết hợp `loss_soft`.
- **Siêu tham số KD chưa tối ưu cho bài toán 2 lớp:** Với bài toán nhị phân, `T = 4.0, ALPHA = 0.7` làm phân phối quá phẳng; cần khảo sát trên `val_ds` với `T ∈ {1.5, 2.0}`, `ALPHA ∈ {0.3, 0.5}`, tăng `EPOCHS = 4–5` và `LR` phù hợp cho Student.

### 4.4. Thiếu các hạng mục đánh giá bắt buộc trong thuyết minh & tránh lạc hướng tiếng Việt
- **Cần bổ sung vào khung đánh giá chính thức:**
  - Baseline cổ điển: **TF-IDF + Logistic Regression**.
  - Đủ 5 cấu hình: **A0** (nhãn cứng), **A1** (nhãn cứng + soft prob), **A2** (nhãn cứng + giải thích chưa lọc), **A3** (nhãn cứng + giải thích đã lọc chất lượng), **A4** (chọn ngẫu nhiên cùng số lượng giải thích với A3).
  - Chạy tối thiểu **3 seeds** → báo cáo Mean ± Std + **khoảng tin cậy bootstrap 95%**.
  - **Đo thêm CPU Latency** và **tách riêng thời gian phân loại vs thời gian sinh giải thích**.
  - Quy trình **2 thành viên chấm độc lập 100 lời giải thích** (bằng chứng, tính nhất quán, mức dễ hiểu) + thành viên thứ 3 đối chiếu bất đồng.
- **Không cần tốn công hỗ trợ tiếng Việt:** Thuyết minh hướng tới bộ dữ liệu mở quốc tế (truyền thống + AI tạo sinh) và công bố bài báo hội thảo quốc tế (ISBN/ISSN). Nhóm nên tập trung 100% vào tiếng Anh để làm thật sâu và chặt chẽ.

---

## 5. Kế hoạch hành động tiếp theo theo đúng phân công trong `proposal.docx`

| Thành viên | Nhiệm vụ ưu tiên ngay sau bản prototype này | Đầu ra cụ thể |
| :--- | :--- | :--- |
| **Phan Khánh An** *(Chủ trì Dữ liệu & Đánh giá lỗi)* | 1. Chọn lại ít nhất 2 nguồn **thuần Phishing + Hợp lệ** (không đồng nhất Spam TREC).<br>2. Giữ `ferb.csv` (hoặc bộ AI phishing mở) làm tập kiểm tra email AI / khác nguồn.<br>3. Sửa lỗi xóa `subject` rỗng (`fillna("")`), lọc trùng & **gần trùng**, chia tập theo nhóm email gốc và lưu danh sách split + mã băm (hash). | Bộ dữ liệu sạch + file chia tập cố định (`train/val/test/cross-source/ai-test`) + mô tả nguồn. |
| **Phan Phước Nghĩa** *(Chủ trì Teacher, Tín hiệu KD & Bài báo)* | 1. Chọn 1 **LLM trọng số mở** làm Teacher (vd `Qwen2.5-7B-Instruct` / `Llama-3.1-8B-Instruct`).<br>2. Thiết kế prompt sinh đồng thời **xác suất 2 lớp + lời giải thích ngắn kèm đoạn trích bằng chứng** trên tập Train.<br>3. Xây dựng **bộ lọc chất lượng lời giải thích** (khớp nhãn huấn luyện, bằng chứng có thật trong email, không suy diễn ngoài email). | Tập tín hiệu chưng cất (`soft_probs` + `rationales_raw` + `rationales_filtered`) + thống kê tỷ lệ mẫu vượt bộ lọc. |
| **Lê Đăng Hoàng Anh** *(Chủ trì Student `A0–A4`, Hiệu năng & Demo)* | 1. Bổ sung baseline **TF-IDF + Logistic Regression**.<br>2. Chuyển Student sang mô hình gọn nhẹ sinh được văn bản (gợi ý: **`google/flan-t5-small`** hoặc `Qwen2.5-0.5B`) và dựng khung huấn luyện thống nhất cho **`A0, A1, A2, A3, A4`**.<br>3. Khảo sát `T`, `ALPHA`, `LR`, `Epochs` trên `val_ds`; chạy **3 seeds** + tính bootstrap 95% CI; đo latency (GPU + CPU, tách phân loại và sinh giải thích); xây demo Streamlit. | Bộ mã nguồn tái lập `A0–A4` + bảng so sánh chuẩn khoa học + ứng dụng minh họa. |

---

## 6. Ba câu hỏi cần cả nhóm chốt trong buổi họp tới
1. **Chốt bộ dữ liệu chính:** Nhóm sẽ dùng cặp nguồn **thuần Phishing + Ham** nào thay cho TREC (và có dùng `ferb.csv` làm tập test email do AI tạo sinh không)?
2. **Chốt cặp mô hình Teacher – Student:** Nhóm chọn **Teacher LLM** nào (`Qwen2.5-7B-Instruct` hay `Llama-3.1-8B-Instruct`, chạy trên Colab/Kaggle hay máy trường) và **Student** nào (`flan-t5-small` theo đúng *Distilling Step-by-Step* hay `Qwen2.5-0.5B`)?
3. **Chốt định dạng lời giải thích & bộ lọc:** Lời giải thích ngắn nên giới hạn bao nhiêu câu/token và yêu cầu trích dẫn nguyên văn (exact substring) từ email để bộ lọc tự động kiểm tra bằng chứng dễ dàng và khách quan?
