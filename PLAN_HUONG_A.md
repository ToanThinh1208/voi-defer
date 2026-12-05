# Kế hoạch hướng A — "When to commit?" (deadline TAIMMA 10/12/2026)

> Paper hiện tại hỏi: *"Có nên xem thêm frame 15 cho 10% object không, và diện tích box có giúp chọn không?"* → kết quả âm, headroom nhỏ.
> Paper mới hỏi: *"Với một biển báo/đèn đang tiến lại gần, **lúc nào** hệ thống nên chốt đáp án?"* → bài toán đánh đổi **độ chính xác ↔ độ trễ**, có headroom lớn và có method mới (RAC).

---

## 1. Đổi hướng idea

### 1.1. Bài toán mới
- Mỗi object là một **track** gồm nhiều frame, theo thứ tự từ xa đến gần (GTSRB có 30 frame/track; LISA và DTLD là video).
- Ở mỗi frame `t`, hệ thống gọi classifier 1 lần (chi phí = 1 call), gộp bằng chứng từ frame 0..t (cumulative mean logits), rồi quyết định **chốt ngay** hoặc **chờ frame sau**.
- Hết track thì bắt buộc chốt.
- Đo bằng **đường cong accuracy theo số call trung bình mỗi track** (≈ độ trễ). Một policy tốt nằm phía trên-bên trái.

### 1.2. Method đề xuất: RAC — Repair-Aware Commit
Insight lấy từ paper cũ (Table 3–4): *"không chắc chắn" ≠ "chờ thêm sẽ sửa được"*.
- `a_t = P(đúng nếu chốt bây giờ)`
- `b_t = P(đúng nếu chờ thêm H frame)`
- **score_t = a_t − max(0, b_t − a_t)**: chốt khi đã đủ chắc, **hoặc** khi chờ thêm cũng không cứu được (track khó vĩnh viễn thì chốt sớm, không phí thời gian).
- Feature (chỉ dùng thông tin ≤ t): p_max, margin, entropy của bằng chứng gộp và của frame hiện tại, Δmargin, độ ổn định dự đoán (run length, agree fraction), số frame đã xem; **+geo**: log area, tốc độ lớn lên của box, tổng tăng trưởng; DTLD có thêm vận tốc xe.
- Mô hình: GBDT nhỏ (HistGradientBoosting), trọng số 1/T mỗi step để mỗi track có trọng số như nhau. Threshold được calibrate trên score **out-of-fold** của tập policy (đã sửa lỗi in-sample over-confidence).

### 1.3. Câu hỏi nghiên cứu (thay RQ1–RQ3 cũ)
| RQ | Câu hỏi | Bằng chứng |
|---|---|---|
| RQ1 | Headroom có thật không? Accuracy tăng thế nào theo vị trí trong track, với từng backbone? | `fig_headroom.png`, `headroom_by_position.csv` |
| RQ2 | RAC có hơn confidence / margin / stability / fixed-delay ở cùng ngân sách call không? | `auc_table.csv`, `contrasts.csv` (AUC-B, B = 1.5…8) |
| RQ3 | Để đạt 99% accuracy của "chờ đến frame cuối", RAC tiết kiệm bao nhiêu call? | operating point `match_end` |
| RQ4 | Diện tích và tốc độ lớn lên của box có giúp **trong framing này** không? (giả thuyết cũ, giờ là ablation của method dương) | `rac+geo` vs `rac`, `cn+geo` vs `cn` |
| RQ5 | Kết luận có giữ qua 6 backbone và 4 dataset không? Backbone nhỏ + RAC có rẻ hơn backbone lớn chờ đến cuối không? | bảng theo backbone + `backbone_cost.csv` |

### 1.4. Claim dự kiến (chỉ viết sau khi có số)
1. Chọn **thời điểm** quan trọng hơn chọn **object**: trên GTSRB, accuracy tăng mạnh theo vị trí (paper cũ: F0 75% → F15 86%).
2. RAC đạt AUC-B cao nhất và cần ít call hơn X% để đạt 99% accuracy cuối track, nhất quán trên ≥ 5/6 backbone.
3. Geometry có giá trị khi được dùng để dự đoán **bao lâu nữa object đủ rõ** (growth rate), chứ không phải như một feature tĩnh. Nếu không đúng, đây vẫn là một kết quả trung thực, nhất quán với paper cũ.

---

## 2. Dataset

| # | Dataset | Ưu tiên | Lấy ở đâu | Vai trò | Ghi chú |
|---|---|---|---|---|---|
| 1 | **GTSRB (full 30 frame)** | Bắt buộc | Kaggle `meowmeowmeowmeowmeow/gtsrb-german-traffic-sign` (đã dùng) | Dataset chính, track dài, sạch | Dedup pixel giữa các track bật sẵn. Không còn cần loại 261 pilot vì đây là nghiên cứu mới (ghi rõ trong paper) |
| 2 | **LISA Traffic Light (full sequence)** | Bắt buộc | Kaggle LISA light (đã dùng) | Video thật, có ngày/đêm, group theo clip | Track bị đổi trạng thái vẫn bị loại như cũ |
| 3 | **DTLD (tập con)** | Nên có | traffic-light-data.com (cần **đăng ký**, dữ liệu rất nặng) | Track ID có sẵn, 15 Hz, có vận tốc xe → feature speed | Chỉ tải 2–3 thành phố (`dtld.cities`). **Bắt buộc xem `crop_preview.png`**: ảnh là Bayer 12-bit, sai màu thì đổi `dtld.bayer` |
| 4 | LISA Traffic Sign | Phụ / phụ lục | Kaggle (đã dùng) | Thêm 1 điểm dữ liệu cho biển báo | Nhỏ. Nếu `data_summary.json` có < 20 group thì đặt `sequence.group_by: track` và ghi rõ là có thể rò rỉ cảnh |

**Gate tải DTLD:** nếu đến **tối 6/12** vẫn chưa tải và crop xong 1 thành phố thì bỏ DTLD, đưa vào limitations. Không thêm dataset nào khác.

---

## 3. Backbone

| Tier | Backbone (timm) | Input | Lý do | Seed |
|---|---|---|---|---|
| 1 – bắt buộc | `resnet18` (tv_in1k) | 64 | Nối với paper cũ | GTSRB 5, khác 3 |
| 1 | `mobilenetv3` (large_100) | 96 | Edge / real-time | 3 |
| 1 | `efficientnet_b0` | 96 | CNN hiệu quả | 3 |
| 2 – nên có | `resnet50` (tv2_in1k) | 96 | CNN lớn | 3 |
| 2 | `convnext_tiny` (in22k→1k) | 96 | CNN hiện đại | 3 |
| 2 | `vit_small` (augreg in21k→1k) | 112 | Transformer | 3 |
| 3 – nếu dư GPU | `dinov2_small` | 112 | Foundation model | 3 |

Lý do chọn: 6 backbone trải từ 4M đến 28M tham số, cả CNN lẫn ViT. Đây là cái reviewer cần để tin kết quả không phụ thuộc vào một model. Thời gian mỗi call (batch 1, T4) đo bằng lệnh `benchmark`, dùng cho trục "ms" trong figure hiệu năng.

### Ước lượng compute (ước tính thô, kiểm lại sau job đầu tiên trong log)
- Mỗi job = 1 backbone × 1 seed × 1 fold. GTSRB: khoảng 15k frame train/job.
- Ước tính trên T4: resnet18 khoảng 1 phút/job, mobilenet/effnet khoảng 2 phút, resnet50/convnext/vit khoảng 4–5 phút.
- GTSRB (6 backbone, 5 seed cho resnet18, 3 seed cho còn lại, 3 fold) ≈ 65 job ≈ 2–3 giờ GPU, chia 2 GPU còn khoảng 1.5 giờ.
- LISA Light và DTLD tập con: tương tự hoặc nhỏ hơn.
- Quota Kaggle 30 GPU-giờ/tuần là đủ, **với điều kiện không chạy lại nhiều lần**.

---

## 4. Ablation (chỉ chạy CPU, không cần train lại)
Logit đã lưu, nên mỗi ablation chỉ cần một config con (`inherit: gtsrb.yaml` rồi đổi 1 tham số) và chạy lại `evaluate` với cùng `--out` nhưng `--eval-name` khác (ví dụ `--eval-name eval_agg_last`):
- [ ] `policy.aggregate`: `mean` (chính) / `last` / `ema`
- [ ] `policy.horizon` H ∈ {1, 3, 5, 10}
- [ ] Mô hình: GBDT (chính) so với logistic (`rac-logit+geo`), đã có sẵn
- [ ] Bỏ nhóm feature: `rac` (không geo) so với `rac+geo`, đã có sẵn
- [ ] Chỉ trên resnet18 GTSRB: `split.crossfit_k: 3` (policy được học trên nhiều track hơn, xử lý điểm yếu W1 cũ). Lưu ý cần train thêm.

---

## 5. Lịch 5 ngày (gate quyết định in đậm)

| Ngày | GPU (Kaggle) | Người (code / viết) |
|---|---|---|
| **T7 6/12** | Push repo → GTSRB: `prepare` + Tier 1 (3 backbone). Song song: đăng ký và tải DTLD | Xem `crop_preview.png`, `data_summary.json`, `fig_headroom.png`. **Gate 1: accuracy theo vị trí trên GTSRB phải tăng rõ (≥ 8–10 pp từ đầu đến cuối track). Nếu không, dừng và báo lại.** |
| **CN 7/12** | GTSRB Tier 2; LISA Light Tier 1 | Đọc `summary.md` GTSRB. **Gate 2: RAC (hoặc ít nhất một policy học được) phải hơn margin về AUC-B với CI không chứa 0 trên ≥ 2/3 backbone Tier 1.** Nếu không: chuyển claim sang "benchmark + phân tích" và vẫn viết được |
| **T2 8/12** | LISA Light Tier 2; DTLD tập con Tier 1; LISA Sign Tier 1 | Chạy ablation CPU. Bắt đầu viết Method và Setup |
| **T3 9/12** | Phần còn thiếu, `benchmark` cho mọi backbone | Viết Results và Analysis, làm figure |
| **T4 10/12** | Không chạy gì mới | Hoàn thiện, kiểm số, nộp |

---

## 6. Viết lại paper

**Tiêu đề gợi ý:** *"When to Commit? Repair-Aware Early Decisions for Approaching Traffic Signs and Lights"*

**Abstract (khung, điền số sau):** Bài toán (độ trễ ↔ accuracy khi object tiến lại gần) → hạn chế của rule confidence/margin (dừng theo độ không chắc chắn, không theo khả năng được sửa) → RAC → kết quả trên 4 dataset × 6 backbone: +X AUC-B, −Y% call ở cùng accuracy → geometry giúp/không giúp ở đâu.

**Cấu trúc:**
1. Intro: ví dụ biển 50/80, câu hỏi chọn thời điểm. Nêu kết quả paper cũ như **motivation**: chọn object với 1 view thêm có headroom rất nhỏ, trong khi chờ thì thắng.
2. Related: early exit theo thời gian (FrameExit, AdaFrame), learning-to-defer (Mozannar & Sontag 2020), cascade deferral [Jitkrittum 2023], selective classification, TSR theo thời gian.
3. Problem & RAC (công thức `a − (b−a)₊`, feature causal, calibrate out-of-fold).
4. Setup: dataset (bảng: track, frame/track, group, class), backbone (bảng: params, ms/call), protocol (fold group-disjoint, cluster bootstrap theo video/clip).
5. Results: headroom (Fig.), bảng AUC-B theo backbone × dataset (Table chính), accuracy-latency curve (Fig.), `match_end` savings.
6. Analysis: ablation geo, aggregate, H; chi phí (backbone nhỏ + RAC so với backbone lớn chờ đến cuối); ngày/đêm (LISA Light).
7. Limitations: annotation box có sẵn (chưa có detector/tracker), LISA Sign nhỏ, DTLD chỉ là tập con.

**Tái dùng từ paper cũ:** cách hạch toán repair/spoil (đưa vào motivation và analysis), các nguyên tắc thống kê (paired, cluster bootstrap, pre-declared endpoint). Viết gọn hơn, gom caveat về một chỗ.

**Endpoint chính (khai báo trước khi xem kết quả):** AUC-B (mean accuracy trên lưới ngân sách 1–12 call) của `rac+geo` so với `margin`, gộp 3 fold, trung bình qua seed, CI cluster bootstrap 95%.

---

## 7. Checklist

### Code (đã làm trong commit này)
- [x] `src/commit/sequences.py`: GTSRB full track, LISA Sign/Light full sequence (hook trong `voi/lisa.py`), DTLD v2 JSON, synthetic
- [x] `src/commit/cache.py`: crop một lần vào `crops_*.npy`, `crop_preview.png`
- [x] `src/commit/splits.py`: 3 fold group-disjoint (video/clip/route), vai trò backbone/policy, tùy chọn cross-fit
- [x] `src/commit/models.py`: 7 backbone timm, augment trên GPU (không flip), AMP, early stopping, đo ms/call
- [x] `src/commit/policies.py`: fixed/confidence/margin/stable, CN, **RAC**, feature causal
- [x] `src/commit/evaluate.py`: calibrate threshold out-of-fold → áp lên test, AUC-B, `match_end`, cluster bootstrap ghép cặp
- [x] `src/commit/run.py`: `prepare / train / benchmark / evaluate / all`, resume được, chia shard cho 2 GPU
- [x] `configs/commit/*.yaml`, `notebooks/run_commit_kaggle.ipynb`, `tests/test_commit.py` (7 test pass trên CPU)

### Cần làm (theo thứ tự)
- [ ] Commit và push lên GitHub (notebook clone từ `REPO_URL`)
- [ ] Chạy `python -m unittest tests/test_commit.py` trên Kaggle (cell 1 đã có sẵn)
- [ ] GTSRB: prepare → train Tier 1 → **Gate 1** → train Tier 2 → evaluate → benchmark
- [ ] LISA Light: như trên
- [ ] DTLD: đăng ký, tải 2–3 thành phố, `prepare`, **kiểm tra màu ảnh**, train Tier 1 (Tier 2 nếu kịp)
- [ ] LISA Sign: Tier 1 (phụ lục)
- [ ] Ablation CPU (mục 4)
- [ ] Figure hiệu năng: accuracy theo ms (call × `ms_b1_median`) cho mọi backbone trên cùng một trục
- [ ] Viết lại paper (mục 6), cập nhật repo URL và commit hash trong paper
- [ ] Kiểm số: mọi con số trong paper truy được về `eval/*.csv`

---

## 8. Lệnh chạy

```bash
# smoke test CPU (khoảng 3 phút)
PYTHONPATH=src python -m unittest tests/test_commit.py -v
PYTHONPATH=src python -m commit.run all --config configs/commit/synthetic.yaml --out /tmp/smoke --device cpu

# dataset thật (mỗi bước resume được)
PYTHONPATH=src python -m commit.run prepare   --config configs/commit/gtsrb.yaml --data <GTSRB_ROOT> --out results_commit/gtsrb
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python -m commit.run train --config configs/commit/gtsrb.yaml --out results_commit/gtsrb \
    --backbones resnet18,mobilenetv3,efficientnet_b0 --shard 0 --num-shards 2 --device cuda:0 &
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -m commit.run train --config configs/commit/gtsrb.yaml --out results_commit/gtsrb \
    --backbones resnet18,mobilenetv3,efficientnet_b0 --shard 1 --num-shards 2 --device cuda:0 &
wait
PYTHONPATH=src python -m commit.run benchmark --config configs/commit/gtsrb.yaml --out results_commit/gtsrb --device cuda:0
PYTHONPATH=src python -m commit.run evaluate  --config configs/commit/gtsrb.yaml --out results_commit/gtsrb
```

**Đầu ra chính** (`<out>/eval/`): `summary.md`, `auc_table.csv`, `budget_table.csv`, `contrasts.csv`, `calibration_summary.csv`, `headroom_by_position.csv`, `fig_headroom.png`, `fig_accuracy_latency.png`, `per_track.parquet`.

## 9. Rủi ro và phương án
| Rủi ro | Dấu hiệu | Phương án |
|---|---|---|
| Headroom LISA nhỏ (như paper cũ: F15 ≈ F0) | `fig_headroom` phẳng | Giữ LISA làm "negative control", GTSRB + DTLD làm dataset chính |
| RAC không hơn margin | Gate 2 thất bại | Paper thành benchmark + phân tích "uncertainty ≠ repairability" trên 4 dataset × 6 backbone (vẫn tốt hơn bản cũ) |
| DTLD không kịp | Chưa tải xong tối 6/12 | Bỏ, ghi limitations |
| Hết quota GPU | — | Bỏ Tier 3 trước, rồi giảm seed Tier 2 xuống 2 |
| Kaggle session bị ngắt | — | Gắn output cũ làm input, copy vào `OUT`, chạy lại: job xong sẽ bị bỏ qua |
