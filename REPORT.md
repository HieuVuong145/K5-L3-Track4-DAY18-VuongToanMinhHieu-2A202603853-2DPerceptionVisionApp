# ZooLens · Trợ lý tham quan sở thú thông minh

![Demo app](docs/demo.gif)

## 1. Ý tưởng

**Người dùng:** khách tham quan sở thú, đặc biệt là phụ huynh đi cùng trẻ em. **Tình huống:** đứng trước chuồng, chụp con vật qua hàng rào lưới, song sắt hoặc kính rồi hỏi "con gì đây, có nguy hiểm không?".

**App làm gì:** phân loại ảnh vào 10 loài trong danh mục sở thú (sư tử, hổ, báo hoa mai, voi, tê giác, hà mã, hươu cao cổ, ngựa vằn, gấu trúc lớn, khỉ macaque). App ra quyết định theo độ tin cậy `max_prob` và ngưỡng `t` chọn trên val:

- `max_prob ≥ t`: trả **thẻ thông tin** gồm tên Việt, tên khoa học, chế độ ăn, tình trạng IUCN, mức nguy hiểm và khuyến nghị an toàn. Loài đó được ghi vào "Sổ tham quan" (đếm số loài đã gặp).
- `max_prob < t`: **từ chối đoán bừa** và hiện cảnh báo *"Chưa đủ độ tin cậy — vui lòng chụp gần hơn hoặc loài này không có trong danh mục sở thú"*.

**Cái giá của lỗi:** với trẻ em, một thẻ sai loài nguy hại hơn một lần từ chối. Ví dụ app gọi một con báo là "hươu cao cổ — nguy hiểm: trung bình". Vì vậy app ưu tiên precision của thẻ.

**Con số "dùng được"**, chốt trên val *trước* khi đo test ([docs/model-selection.txt](docs/model-selection.txt)):

- **precision_thẻ ≥ 0.90**: trong 10 thẻ trả ra, tối đa 1 thẻ sai. Ảnh loài ngoài danh mục mà vẫn nhận thẻ thì tính là sai.
- **coverage_đúng ≥ 0.75**: ít nhất 3/4 ảnh của 10 loài nhận được thẻ đúng.

## 2. Dữ liệu (data card)

| Mục | Nội dung |
|---|---|
| Nguồn | Ảnh chụp thật của cộng đồng trên **Wikimedia Commons**, tải bằng [src/download_raw_data.py](src/download_raw_data.py) qua API, từ khoá kiểu `"Panthera leo zoo"`. Không dùng dataset ML có sẵn. |
| Thô | 500 ảnh (10 loài × 50) + 140 ảnh **ngoài danh mục (OOD)** (10 loài × 14: báo săn, khỉ đột, gấu trúc đỏ, gấu nâu, sói, chuột túi, hồng hạc, lạc đà, cá sấu, đà điểu). Có cố ý chọn loài *dễ nhầm* (báo săn ~ báo hoa mai, khỉ đột ~ khỉ, gấu trúc đỏ ~ gấu trúc). |
| Phần tự làm | Tự chọn danh mục loài và từ khoá; **rà từng ảnh** (640 ảnh, xem qua lưới thumbnail có đánh số; trợ lý AI hỗ trợ xem và đề xuất loại, người làm duyệt lại danh sách); loại 102 ảnh có lý do ghi trong [data/removed.csv](data/removed.csv); viết luật chia theo nguồn, phát hiện ảnh gần trùng và tập OOD để đo việc từ chối. |
| Lý do loại (102) | 43 ảnh chụp liên tiếp gần như trùng · 30 không thấy rõ con vật (chuồng trống, quá nhỏ) · 8 chỉ thấy một bộ phận (chân lạc đà, mắt hổ, tai ngựa vằn) · 6 sai loài (khỉ đầu chó *Papio* trong lớp khỉ, báo tuyết, hươu cao cổ trong lớp ngựa vằn) · 6 có **mặt người nhận diện được** · 5 không phải ảnh động vật sống (phân, xương, mẫu nhồi bảo tàng, ảnh ghép) · 2 quá tối · 2 ảnh lịch sử của quagga đã tuyệt chủng. |
| Nhãn | Nhãn lớp lấy theo từ khoá tìm kiếm, rồi **soát tay từng ảnh** khi lọc. Ảnh không chắc loài (chính tác giả ghi "Unidentified monkey") bị loại. |
| Sau lọc | **405 ảnh 10 loài** (26–34 ảnh/loài train) từ 131 tác giả; **133 ảnh OOD** từ 53 tác giả. Resize cạnh dài 384 px → [dataset/](dataset/) (24 MB). |
| Chia | train **285** / val **61** / test **59** (khoảng 70/15/15 mỗi loài); OOD: ood_val **101** / ood_test **32**. Chi tiết từng ảnh ở [dataset/split.csv](dataset/split.csv), log chia ở [docs/dataset-build-log.txt](docs/dataset-build-log.txt). |
| Chống rò rỉ | Đơn vị chia là **tác giả Commons (`source_group`)**: mọi ảnh của một người (cùng buổi chụp, cùng sở thú, cùng cá thể) nằm trong đúng một split, kể cả khi người đó chụp nhiều loài. Ảnh gần trùng giữa hai tác giả (dHash, Hamming ≤ 6) thì gộp hai nhóm làm một. Script tự `assert` không nhóm nào nằm ở hai split. Ảnh OOD của tác giả đã có ảnh trong train chỉ được vào ood_val; **test và ood_test không chung tác giả với split nào khác**. Augmentation chỉ áp dụng sau khi chia, trong lúc train. |
| License | Tất cả ảnh đều có license mở, ghi theo từng ảnh trong `split.csv` (tác giả, license, URL gốc): CC BY-SA 4.0 (211), CC BY-SA 3.0 (124), CC BY 2.0 (41), CC BY-SA 2.0 (34), CC0 (28), FAL (26), Public domain (23), các loại CC BY/BY-SA khác. Ảnh trong `dataset/` là bản resize (tác phẩm phái sinh), phân phối lại theo cùng license và ghi công tác giả gốc. |
| Riêng tư | Loại mọi ảnh thấy rõ mặt người (nhân viên, khách). Còn lại vài ảnh có người rất nhỏ hoặc quay lưng, không nhận diện được. |

Ảnh thô `data_raw/`, `data_raw_ood/` không đưa lên Git (`.gitignore`); chạy lại script tải để tái tạo.

## 3. Model và train

- **Bài toán:** phân loại ảnh 10 lớp, kèm từ chối bằng ngưỡng `max_prob`.
- **Model chốt:** **MobileNetV3-Large** pretrained ImageNet (torchvision `IMAGENET1K_V2`), thay lớp cuối bằng 10 lớp và **fine-tune toàn bộ mạng**. Lý do: nhẹ (4.2 M tham số, 17 MB) nên chạy được trên điện thoại hoặc web ngay tại sở thú; ít ảnh (285) thì transfer learning là bắt buộc.
- **Cấu hình:** ảnh 224 px (đủ cho phân loại loài, nhanh trên laptop); AdamW với lr backbone 2e-4, lr head 1e-3 (head mới học nhanh hơn, backbone chỉ chỉnh nhẹ); weight decay 1e-4; cosine schedule; 20 epoch; batch 32; label smoothing 0.1; seed 18. **Checkpoint chọn theo val_acc**, hoà thì theo val_loss thấp hơn → epoch 13.
- **Augmentation "sở thú"** ([src/common.py](src/common.py)): RandomResizedCrop(0.45–1), lật ngang, ColorJitter, cộng thêm phần tự viết: **phủ lưới hàng rào / song sắt** (lưới ô vuông, mắt cáo xoay 45°, song dọc; màu, độ dày, khoảng cách ngẫu nhiên, có làm mờ) với p = 0.5, **vệt loá kính** p = 0.25, Gaussian blur p = 0.2. Mục đích là mô phỏng đúng cách khách chụp. Ví dụ (hàng trên là ảnh gốc, hàng dưới là ảnh sau augmentation):

  ![Augmentation hàng rào/kính](docs/aug-examples.jpg)

- **Nơi train:** MacBook M1 Pro (GPU MPS), khoảng 3.5 phút mỗi run.
- **Log:** [docs/train-log.csv](docs/train-log.csv) (run chốt), cả 3 run và config ở [docs/train-logs/](docs/train-logs/).

## 4. Đo trung thực

Kết quả test: Accuracy = 0.966

Trên **59 ảnh test** (10 loài, 43 tác giả) và **32 ảnh ood_test** (8 loài ngoài danh mục, 23 tác giả). Model và ngưỡng **t = 0.67** đã chốt trên val trước khi chạy test. Test chỉ chạy một lần: script khoá lại, chạy lần nữa phải dùng `--force`, và lần tái tạo cho ra số giống hệt. Log: [docs/test-metrics.txt](docs/test-metrics.txt), dự đoán từng ảnh: [docs/test-predictions.csv](docs/test-predictions.csv).

| Chỉ số trên test | Giá trị | Mục tiêu | |
|---|---|---|---|
| top-1 accuracy (không ngưỡng) | **0.966** (57/59) · macro-F1 0.963 | | |
| **precision_thẻ** (test ∪ ood_test) | **0.887** (47/53) | ≥ 0.90 | ❌ hụt 1 thẻ |
| **coverage_đúng** | **0.797** (47/59) | ≥ 0.75 | ✅ |
| thẻ sai loài trên ảnh 10 loài | **0** | | ✅ |
| tỉ lệ từ chối ảnh OOD | 0.813 (26/32) | | |
| từ chối oan (top-1 đúng nhưng conf < t) | 10 / 59 | | |

**Kết luận trung thực:** mục tiêu coverage đạt. Mục tiêu precision **hụt sát** (0.887 so với 0.90). **Cả 6 thẻ sai đều là ảnh loài ngoài danh mục**; với 10 loài trong danh mục, app không trả thẻ sai lần nào (selective accuracy = 1.0). Ngưỡng được giữ nguyên sau khi xem test, vì chỉnh theo test là dùng test để chọn cấu hình.

![Ma trận nhầm lẫn test](docs/confusion-test.png)

Có 18 ảnh lỗi, tất cả nằm trong [docs/errors/](docs/errors/). Phân tích các lỗi đại diện:

**Lỗi 1: Báo săn bị nhận là báo hoa mai (4/4 ảnh ood_test, conf 0.68–0.89). Đây là lỗi nặng nhất.**
![Báo săn → báo hoa mai](docs/errors/13_ood_bi_nhan_ood_bao_san_as_bao.jpg)
Model softmax là *closed-set*: buộc phải chia xác suất cho 10 loài, nên một con mèo lớn lông đốm vàng sẽ dồn gần hết vào "báo hoa mai". Hai loài khác nhau ở vết đốm đặc (báo săn) và hoa thị rỗng (báo hoa mai), cùng vệt "nước mắt" đen trên mặt. Ở 224 px, ảnh nhóm báo săn nằm xa thì những chi tiết đó gần như mất. Lỗi này **đã thấy trên val** (5/9 báo săn ood_val bị nhận) nhưng không thể sửa bằng ngưỡng: nâng t lên 0.90 để chặn hết thì coverage tụt còn khoảng 0.15. Hậu quả thực tế vẫn nhẹ, vì thẻ báo hoa mai cũng ghi "nguy hiểm rất cao, luôn đứng sau rào" giống báo săn.

**Lỗi 2: Sói (0.71) và chuột túi (0.68) bị nhận là sư tử.**
![Sói → sư tử](docs/errors/18_ood_bi_nhan_ood_soi_as_su_tu.jpg)
![Chuột túi → sư tử](docs/errors/17_ood_bi_nhan_ood_chuot_tui_as_su_tu.jpg)
Cả hai là thú lông vàng nâu, đứng trên nền đất cát giống chuồng sư tử, nên model học "màu lông + nền" nhiều hơn hình dáng. Ở 5/7 ảnh sói khác, lớp sư tử cũng là top-1 nhưng dưới ngưỡng (0.46–0.58), nên ngưỡng đã chặn phần lớn. Hai ảnh này nằm ngay trên ngưỡng.

**Lỗi 3: Tê giác bị từ chối oan 4/5 ảnh test, và 1 ảnh top-1 sai thành voi.**
![Tê giác ở xa bị từ chối](docs/errors/10_tu_choi_oan_te_giac_as_te_giac.jpg)
![Tê giác cận cảnh → voi](docs/errors/12_tu_choi_dung_luc_te_giac_as_voi.jpg)
Nguyên nhân nằm ở dữ liệu: **cả 28 ảnh tê giác train đến từ một tác giả**, tức một sở thú và có lẽ chỉ 1–2 cá thể, chụp dưới nắng trên nền đất đỏ. Ảnh test đến từ 5 sở thú khác, nên con vật ở xa giữa cây cối (conf 0.24) hay cận cảnh da xám (giống voi) đều kém tự tin. Chia theo nguồn đã làm lộ ra điểm yếu này; chia ngẫu nhiên theo ảnh sẽ che mất nó. Tương tự, hươu cao cổ bị từ chối oan 3/6 ảnh: đều là ảnh cận đầu, trong khi train phần lớn là toàn thân.

**Lỗi 4: Sư tử sau lưới mắt cáo cận mặt bị nhầm thành khỉ (0.48).**
![Sư tử sau lưới → khỉ](docs/errors/06_tu_choi_dung_luc_su_tu_as_khi.jpg)
Lưới chiếm gần hết khung hình, và ảnh "khỉ sau lưới" là kiểu ảnh phổ biến nhất trong lớp khỉ. Model dùng lưới như một đặc trưng của lớp khỉ, tức một shortcut. App đã **từ chối** ảnh này nên không gây hại; đây đúng là việc ngưỡng cần làm.

**Giới hạn của phép đo:**
- Test nhỏ: 59 + 32 ảnh, mỗi loài chỉ 5–7 ảnh, nên một ảnh thay đổi accuracy của loài đó khoảng 15–20 điểm. Khoảng tin cậy 95% của precision_thẻ 47/53 vào khoảng 0.77–0.95, nên chưa thể khẳng định đạt hay hụt mục tiêu 0.90 một cách chắc chắn.
- Ảnh Commons đa phần do người chụp có kinh nghiệm, rõ hơn ảnh điện thoại của trẻ em. Chưa có ảnh tự chụp tại sở thú Việt Nam.
- Tỉ lệ OOD trong test (32/91) là do mình chọn; ngoài đời tỉ lệ khác sẽ đổi precision_thẻ.
- 8 loài OOD không phủ hết những gì khách có thể chụp (người, biển báo, chim nhỏ…).

## 5. App

**Web app Gradio** [src/app.py](src/app.py), dùng lõi quyết định chung trong [src/predictor.py](src/predictor.py). Có thêm CLI [src/predict.py](src/predict.py).

- Đầu vào: tải ảnh, chụp webcam/điện thoại, hoặc dán ảnh.
- Model trả `max_prob` → so với ngưỡng trong `models/conf.txt` (0.67, chọn trên val):
  - **Đủ tin cậy:** thẻ xanh gồm tên Việt và emoji, tên khoa học, huy hiệu **IUCN** có màu theo mức, huy hiệu **mức nguy hiểm**, chế độ ăn, **khuyến nghị an toàn / khoảng cách**, một "Bạn có biết?" cho trẻ em. Kèm thanh độ tin cậy top-3 để minh bạch.
  - **Dưới ngưỡng:** thẻ vàng *"Chưa nhận ra được"* kèm lời nhắc cụ thể (chụp gần hơn, tránh loá kính, áp ống kính sát mắt lưới) và danh sách 10 loài app biết.
- **Sổ tham quan:** đếm số loài đã gặp trong lượt đi, ví dụ "đã gặp 3/10 loài". Chỉ tính ảnh được nhận, nên ảnh mờ không làm sai sổ.
- Dữ liệu loài nằm trong [src/zoo_info.py](src/zoo_info.py) (IUCN theo đánh giá gần nhất trên iucnredlist.org; khuyến nghị an toàn mang tính tham khảo).

Demo: docs/demo.gif (6 ảnh liên tiếp trong một phiên). Ảnh từng bước trong [docs/demo/](docs/demo/), đầu ra CLI cùng 6 ảnh ở [docs/demo/cli-output.txt](docs/demo/cli-output.txt). Ảnh mẫu lấy từ test/ood_test *sau khi* đã đo xong.

| Báo hoa mai sau song sắt → thẻ (0.93) | Khỉ sau lưới → thẻ (0.79) | Tê giác ở xa → từ chối (0.24) | Cá sấu (ngoài danh mục) → từ chối (0.60) |
|---|---|---|---|
| ![](docs/demo/01_1_bao_qua_song_sat.png) | ![](docs/demo/02_2_khi_qua_luoi.png) | ![](docs/demo/04_4_te_giac_o_xa.png) | ![](docs/demo/05_5_ca_sau_ngoai_danh_muc.png) |

Ảnh cuối của demo ([06](docs/demo/06_6_bao_san_loi_da_biet.png)) cố ý cho thấy **lỗi đã biết**: báo săn bị nhận là báo hoa mai.

## 6. Thử nghiệm thêm (tuỳ chọn)

So sánh công bằng trên **cùng val** (cùng split, seed 18, 20 epoch, cùng optimizer), chọn bằng luật ghi trước: val_acc → val_fence_acc → ood_auroc ([docs/model-selection.txt](docs/model-selection.txt)). `val_fence_acc` là accuracy khi phủ một lưới hàng rào **cố định theo seed** lên ảnh val, giống nhau cho mọi run, để đo độ bền khi chụp qua chuồng. `ood_auroc` đo khả năng tách ảnh val với ood_val bằng `max_prob`.

| Run | val_acc | val_fence_acc | ood_auroc | Tham số |
|---|---|---|---|---|
| **MobileNetV3-L + zoo-aug** (chốt) | **0.967** | **0.967** | **0.946** | 4.2 M |
| MobileNetV3-L, không zoo-aug | 0.951 | 0.934 | 0.924 | 4.2 M |
| ResNet18 + zoo-aug | 0.918 | 0.902 | 0.853 | 11.2 M |

Augmentation hàng rào/kính giúp cả ba chỉ số. Rõ nhất là khi ảnh val bị phủ lưới: không có zoo-aug thì accuracy tụt 0.951 → 0.934, có zoo-aug thì giữ nguyên 0.967. Chênh lệch chỉ 1–2 ảnh trên 61 nên đây là *xu hướng*, chưa phải kết luận chắc chắn. ResNet18 kém hơn dù lớn hơn, có thể do ít dữ liệu và trọng số ImageNet V1 yếu hơn V2. Đường chọn ngưỡng trên val:

![Chọn ngưỡng trên val](docs/val-threshold.png)

Ngưỡng 0.67 là t nhỏ nhất có precision_thẻ ≥ 0.90 trên val ∪ ood_val. Tại đó: coverage 0.82, từ chối OOD 95%, 0 thẻ sai loài ([docs/val-threshold.csv](docs/val-threshold.csv)).

## 7. Hạn chế và bước tiếp

**App sẽ hỏng ở đâu ngoài đời:**
- **Loài giống loài trong danh mục mà không có trong danh mục**: báo săn, báo đốm Mỹ, báo tuyết, khỉ đầu chó. Model closed-set sẽ tự tin gán sai; ngưỡng `max_prob` không đủ để chặn.
- **Sở thú hoặc cá thể chưa thấy**, nhất là tê giác (train chỉ có một sở thú): app sẽ từ chối nhiều, gây khó chịu dù không trả lời sai.
- Ảnh trẻ em chụp: rung, ngược sáng, con vật nhỏ ở xa, ngón tay che ống kính. Ảnh có nhiều loài cùng lúc (chuồng hỗn hợp hươu cao cổ + ngựa vằn) cũng là điểm yếu, vì app chỉ trả một nhãn.
- Loài trong danh mục nhưng khác phân loài hoặc màu: hổ trắng, báo đen có trong train nhưng rất ít ảnh.

**Nếu có thêm một tuần:**
1. **Tự chụp ảnh tại Thảo Cầm Viên / vườn thú Hà Nội** qua hàng rào bằng điện thoại, làm một tập test "thật" riêng, và bổ sung tê giác, hươu cao cổ từ nhiều sở thú.
2. Thêm **lớp "ngoài danh mục"** huấn luyện bằng ảnh nhiều loài khác (outlier exposure), lấy riêng tác giả với ood_test, đặc biệt là các loài dễ nhầm như báo săn. Hoặc dùng điểm OOD tốt hơn `max_prob` (energy score, khoảng cách Mahalanobis trên embedding) và so sánh trên cùng ood_val.
3. **Temperature scaling** trên val để `max_prob` hiệu chỉnh tốt hơn (label smoothing làm conf bị nén về khoảng 0.9).
4. Export ONNX/TFLite và deploy thành web app công khai hoặc PWA để dùng ngay trên điện thoại tại sở thú.

## 8. Cách chạy lại

Chạy từ gốc repo, Python ≥ 3.10 (đã thử với 3.12). Dataset đã lọc ([dataset/](dataset/)), weights ([models/final.pt](models/final.pt), 17 MB) và ngưỡng ([models/conf.txt](models/conf.txt)) đều nằm trong repo, nên **chỉ cần bước 1 và 5 để chạy app**.

```sh
# 1. Cài đặt
python -m venv .venv && source .venv/bin/activate      # Windows: xem README.md
pip install -r requirements.txt

# 2. (Tuỳ chọn) Tải lại ảnh thô từ Wikimedia Commons rồi dựng lại dataset/
python src/download_raw_data.py --per-class 50            # → data_raw/
python src/download_raw_data.py --ood --per-class 14      # → data_raw_ood/
python src/build_dataset.py                               # lọc theo data/removed.csv, chia theo nguồn → dataset/

# 3. Train 3 cấu hình (khoảng 3.5 phút/run trên M1; CPU chậm hơn nhiều) → runs/<tên>/best.pt, log.csv
PY=python bash src/train_all.sh

# 4. Chọn model + ngưỡng chỉ trên val → models/final.pt, models/conf.txt; rồi đo test MỘT lần
python src/select_on_val.py
python src/evaluate_test.py          # đã đo rồi thì cần --force để tái tạo số trong docs/test-metrics.txt

# 5. Chạy app → mở http://127.0.0.1:7860
python src/app.py
python src/predict.py docs/demo/inputs/*.jpg            # hoặc dùng CLI

# (Tuỳ chọn) Chụp lại demo khi app đang chạy; cần Google Chrome
pip install playwright && python src/record_demo.py
```

Ghi chú: ảnh tải lại từ Commons có thể khác chút nếu tác giả xoá hoặc đổi ảnh; `dataset/split.csv` ghi URL gốc của từng ảnh đã dùng. Train lại trên GPU hoặc máy khác có thể lệch số nhỏ do tính toán không tất định; số trong báo cáo đến từ log trong `docs/`.
