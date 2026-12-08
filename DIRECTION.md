# PACE: hướng đi duy nhất của paper TAIMMA 2027 (branch `pace`)

> **PACE: Paced Adaptive Commitment for Early recognition.** Khi một biển báo hoặc đèn giao thông tiến lại gần xe, hệ thống phải quyết định **lúc nào chốt đáp án** sao cho đúng, sớm và **không vượt ngân sách tính toán**.

File này thay thế `PLAN_HUONG_A.md` và `PLAN_RETRAIN.md`. Mọi thứ cần cho paper (data, backbone, method, đánh giá, notebook) đều nằm trên branch `pace`.

---

## 1. Motivation

1. **Quyết định sớm là vấn đề an toàn.** Object chỉ nằm trong tầm nhìn một khoảng ngắn. Chốt sớm hơn nghĩa là xe có thêm quãng đường để phản ứng.
2. **Tính toán trên xe có ngân sách cứng.** Mỗi frame có nhiều object, mỗi lần gọi classifier đều tốn thời gian.
3. **Ba cách làm phổ biến đều thất bại.** Số liệu bên dưới đo trên các lần chạy hiện có (3 backbone × 4 dataset):

| Cách làm phổ biến | Vấn đề | Bằng chứng |
|---|---|---|
| Chờ cố định K frame | Lãng phí tính toán | Để đạt 99% accuracy của frame cuối, GTSRB cần 23–24 call so với 5.0–6.5 call khi dừng thích ứng (**ít hơn 3.7–4.6 lần**). OpenLane-V2: ít hơn 1.6–1.7 lần. LISA Sign: ít hơn 1.4–2.1 lần |
| Threshold theo confidence, calibrate một lần | Chi phí thực không giữ đúng ngân sách khi dữ liệu thay đổi | LISA Light: mức vi phạm trung bình 26%, **tối đa khoảng 2 lần**. So theo ngân sách danh nghĩa còn **đảo ngược kết luận** (Confidence "thắng" chỉ vì tiêu nhiều call hơn) |
| Chọn backbone theo số tham số | Sai thước đo chi phí | ResNet-18 (11M tham số) mất 3.3 ms/call, còn MobileNetV3 và EfficientNet-B0 (khoảng 4M) mất 8.7–10.7 ms/call ở batch 1 trên T4. GTSRB: **16 ms so với 257 ms** để đạt 99% |

---

## 2. Method: PACE (3 thành phần, kèm 1 thành phần tùy chọn)

| # | Thành phần | Nội dung | Code |
|---|---|---|---|
| 1 | **Causal evidence state** | Gộp bằng chứng từ frame 0..t (cumulative mean logits), kèm các đặc trưng độ ổn định: p_max, margin, entropy, Δmargin, run length, agree fraction, số frame đã xem. Chỉ dùng thông tin quá khứ | `src/commit/policies.py` (`track_steps`) |
| 2 | **Learned commit estimator** | GBDT ước lượng P(đúng nếu chốt bây giờ), trọng số 1/T mỗi step. Chốt khi score ≥ θ. θ được calibrate trên score **out-of-fold** của tập policy | `Scorer("cn")`, `oof_scores` |
| 3 | **Label-free budget pacing** (thành phần mới nhất) | Mỗi track test xong, cập nhật `q ← q − η·(calls − B)/B` trong không gian quantile của score (η = 0.02). Không cần nhãn; chi phí thực bám sát ngân sách B | `src/commit/realized.py` (`paced_budget`) |
| 0 | *(tùy chọn)* **Anytime track encoder** | Stage 1: frame classifier. Stage 2: causal attentive pooling ở mức feature, anytime CE và self-distillation từ prefix dài nhất. Train trên prefix (frame 0, k, 2k, ...) | `src/commit/track_model.py`, tên backbone có hậu tố `+track` |

**Baseline so sánh:** Fixed, Confidence, Margin, Stable (k frame liên tiếp đồng ý), cùng ablation RAC+G (dự đoán tương lai + geometry).

**Đã biết trước:**
- Dự đoán tương lai và geometry (diện tích, tốc độ lớn lên của box) **không giúp** (±0.07 pp).
- Gộp logit có trọng số cũng không giúp (±0.5 pp).

Các kết quả này được trình bày là ablation trung thực, không phải trọng tâm.

**Không được claim quá mức:** trên số liệu hiện có, estimator học được chỉ thắng Confidence rõ ràng trên GTSRB (+1.0 đến +1.25 pp RC-AUC, ít hơn khoảng 32% call), tức dataset duy nhất có frame sau rõ hơn frame trước. Sức mạnh của PACE nằm ở **sự kết hợp "dừng thích ứng + giữ đúng ngân sách + chọn backbone theo độ trễ thực"**.

---

## 3. Data (4 dataset, config trong `configs/commit/`)

| Dataset | Config | Track | Group (không bị tách giữa train và test) | Ghi chú |
|---|---|---|---|---|
| GTSRB (30 frame/track) | `gtsrb.yaml` | 1,307 | track | Frame sau rõ hơn rõ rệt; dataset chính cho learned stopping |
| LISA Traffic Light | `lisa_light.yaml` | khoảng 680 | clip (22) | Có ngày và đêm |
| LISA Traffic Sign | `lisa_sign.yaml` | khoảng 240 | video nguồn (15) | Nhỏ |
| OpenLane-V2 subset B | `openlane_v2.yaml` | 2,879 | segment (589) | Track = `traffic_element.id` trong một segment CAM_FRONT; loại nhãn unknown và track đổi trạng thái; tốc độ xe tính từ pose |
| DTLD | `dtld.yaml` | — | route | Tùy chọn, chưa chạy (cần đăng ký) |

Cả 4 dataset dùng **3 fold, chia theo group**, seed 17. Trong mỗi fold, phần train chia khoảng 70% cho backbone (trong đó 15% làm val) và 30% làm tập policy.

---

## 4. Backbone (7 backbone, cùng frame pipeline)

| Backbone | Input | Trạng thái |
|---|---|---|
| ResNet-18, MobileNetV3-L, EfficientNet-B0 | 64 / 96 / 96 | **Đã có logit** (lần chạy trước) |
| ResNet-50, ConvNeXt-T, ViT-S/16, DINOv2-S | 96 / 96 / 112 / 112 | **Cần train** (3 seed: 17, 29, 42) |
| `resnet18+track` | 64 | Tùy chọn (track encoder) |

Chi phí mỗi lần gọi đo bằng lệnh `benchmark` (batch 1, T4) và được dùng cho trục mili-giây.

---

## 5. Đánh giá (`evaluate` tự sinh ra trong `<out>/eval/`)

- **Endpoint chính, RC-AUC:** accuracy theo **số call thực tế** (lưới 1–8). Kèm theo: số call và **ms** để đạt 99% accuracy của frame cuối.
- **Mức vi phạm ngân sách:** threshold tĩnh so với pacing (`realized_pacing.csv`).
- **Figure:** `fig_realized_curves.png` (accuracy theo call, mỗi backbone một ô), `fig_accuracy_vs_ms.png` (7 backbone trên một trục ms), `fig_headroom.png` (accuracy theo vị trí trong track).
- **Bảng:** `realized_summary.md` / `.csv`, `realized_ms.csv`.
- **CI và bảng ngân sách danh nghĩa cũ: tắt mặc định** (`realized_bootstrap: 0`, `nominal_budget_tables: false`).

---

## 6. Việc cần làm

### 6.1. Train (Kaggle, 2× T4, notebook `notebooks/run_commit_kaggle.ipynb`)
1. Gắn kết quả lần trước của dataset làm Input (thư mục có `frames.parquet` và `logits/`).
2. Cell 0: đặt `DATASET` và `PREV_RESULTS`. Giữ `REPO_BRANCH = "pace"`, `BACKBONES = "resnet50,convnext_tiny,vit_small,dinov2_small"`, `SEEDS = "17,29,42"`.
3. **Run All.** Notebook tự kiểm tra `frames.parquet` khớp từng dòng với bản cũ rồi mới dùng lại logit cũ, sau đó train, đo ms cho cả 7 backbone và đánh giá.
4. Tải `results_<dataset>.zip`.

**Thời gian GPU ước tính** (suy từ log cũ): GTSRB khoảng 2–2.5 giờ, OpenLane-V2 khoảng 2 giờ, LISA Light khoảng 30 phút, LISA Sign khoảng 10 phút. Chạy song song các dataset nếu có nhiều session.

### 6.2. Checklist
- [ ] Push branch `pace` và xóa các branch cũ trên GitHub
- [ ] Train và evaluate GTSRB
- [ ] Train và evaluate OpenLane-V2
- [ ] Train và evaluate LISA Light
- [ ] Train và evaluate LISA Sign
- [ ] *(tùy chọn)* `resnet18+track` trên GTSRB
- [ ] Điền số vào bảng chính: số call / ms để đạt 99%, RC-AUC, mức vi phạm static và paced (7 backbone × 4 dataset)
- [ ] Viết lại paper theo mục 7
- [ ] Kiểm số: mọi con số trong paper truy được về `eval/*.csv`

---

## 7. Cấu trúc paper

**Title gợi ý:** *"PACE: Compute-Budgeted Early Recognition of Approaching Traffic Signs and Signals"*

1. **Introduction:** 3 điểm motivation (mục 1) và 3 đóng góp.
2. **Related work:** early exit theo thời gian và anytime prediction, learning-to-defer / selective classification, budgeted inference, nhận dạng biển báo và đèn theo thời gian.
3. **Problem setup:** track, call, ngân sách, chốt bắt buộc ở frame cuối; tại sao phải đo theo **chi phí thực**.
4. **Method: PACE**, gồm 3 thành phần (mục 2) và hình sơ đồ.
5. **Experimental setup:** 4 dataset (mục 3), 7 backbone (mục 4), protocol (mục 5).
6. **Results:**
   - Figure accuracy theo ms (7 backbone).
   - Bảng chính: số call / ms để đạt 99%.
   - Mức vi phạm ngân sách: static so với paced.
7. **Analysis:**
   - Khi nào learned stopping thắng Confidence (headroom theo vị trí trong track).
   - Ablation: dự đoán tương lai, geometry, cách gộp bằng chứng.
   - Tùy chọn: track encoder.
8. **Limitations:**
   - Dùng box có sẵn, chưa có detector và tracker.
   - ms đo trên GPU T4; trên CPU hoặc thiết bị edge, thứ tự giữa các backbone có thể khác.
   - LISA nhỏ.

---

## 8. Chạy thử nhanh (CPU)

```bash
PYTHONPATH=src python -m unittest tests/test_commit.py -v
PYTHONPATH=src python -m commit.run all --config configs/commit/synthetic.yaml --out /tmp/smoke --device cpu
```
