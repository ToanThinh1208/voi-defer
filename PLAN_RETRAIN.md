# Lần train lại: Anytime Track Model (branch `feat/anytime-track-model`)

## 1. Vì sao đổi (phân tích trên 135 lần chạy cũ: 4 dataset × 3 backbone × seed × fold)
- **Policy dừng không phải nút thắt:** trên LISA Light, LISA Sign và OpenLane-V2, cả 9 policy chỉ cách nhau khoảng 0.5–1 pp khi so ở **số call thực tế**. Learned (CN) thắng Confidence rõ ràng chỉ trên GTSRB (+1.0 đến +1.25 pp RC-AUC, ít hơn 2.3 call để đạt 99%).
- **Lý do:** accuracy từng frame chỉ tăng theo thời gian trên GTSRB (khoảng +4–6 pp từ nửa đầu đến nửa sau track). Trên LISA và OpenLane, đường này gần như phẳng.
- **Gộp logit không cứu được:** mean, log-prob, theo confidence, theo kích thước box hay theo độ tin cậy học được đều chỉ chênh ±0.5 pp, vì lỗi trong một track có tương quan.
- **Đã có kết quả mạnh:** dừng thích ứng so với dừng cố định đạt 99% accuracy của frame cuối với ít hơn khoảng 4 lần số call trên GTSRB (24 → 5–6.5 call).
- **Kết luận:** cần một **classifier theo track tốt hơn**, nghĩa là gộp ở mức feature và train với mục tiêu "đúng sớm", thay vì thêm policy mới.

## 2. Model mới (`src/commit/track_model.py`)
- **Stage 1:** frame classifier giống hệt lần trước (cùng seed), dùng làm baseline nội bộ.
- **Stage 2:** fine-tune thành track model:
  - Causal attentive pooling trên feature của frame 0..t, khởi tạo bằng mean (`score = 0`).
  - Loss gồm frame CE, anytime CE (prefix đúng ở mọi t) và self-distillation `KL(stopgrad p_last || p_t)`.
  - Backbone lr × 0.1, BatchNorm đóng băng, giữ epoch tốt nhất trên val (tính cả epoch 0, nên không tệ hơn khởi tạo).
- **Đầu ra:** `*_agg_logits` (prefix) và `*_logits` (từng frame). `evaluate` tự đánh giá 3 biến thể:
  - `bb`: frame model cũ.
  - `bb+track`: method mới.
  - `bb+track/mean`: cùng mạng, nhưng gộp mean logit của frame head (ablation tách riêng phần pooling).

## 3. Đánh giá chính đã nằm trong pipeline (`src/commit/realized.py`)
- **RC-AUC:** accuracy theo **số call thực tế**, lưới 1–8. Ngoài ra có số call để đạt 99% accuracy của frame cuối.
- **Mức vi phạm ngân sách:** threshold tĩnh so với **pacing** (η = 0.02, không dùng nhãn).
- **Bootstrap ghép cặp theo group:** CN vs Confidence, CN vs Fixed, RAC vs CN, track vs frame, track vs track/mean.
- **File đầu ra:** `eval/realized_summary.md`, `realized_summary.csv`, `realized_contrasts.csv`, `realized_pacing.csv`, `fig_realized_curves.png`.

## 4. Cách chạy (Kaggle, 2× T4, mỗi dataset một session)
1. Gắn kết quả lần trước của dataset đó làm Input (thư mục có `frames.parquet` và `logits/`).
2. Trong notebook `notebooks/run_commit_kaggle.ipynb`, Cell 0: đặt `DATASET`, `PREV_RESULTS` (đường dẫn kết quả cũ). Giữ `REPO_BRANCH = "feat/anytime-track-model"`, `BACKBONES = "resnet18+track,mobilenetv3+track,efficientnet_b0+track"`, `SEEDS = "17,29,42"`.
3. **Run All.** Cell 2b kiểm tra `frames.parquet` mới khớp từng dòng với bản cũ rồi mới dùng lại logit cũ. Nếu báo lỗi, thêm `resnet18,mobilenetv3,efficientnet_b0` vào `BACKBONES` để train lại cả baseline.
4. Tải `results_<dataset>.zip`.

**Ước lượng thời gian** (dựa trên log lần trước, stage 2 khoảng bằng stage 1): GTSRB khoảng 1–1.5 giờ, OpenLane khoảng 1 giờ, LISA Light khoảng 20 phút, LISA Sign khoảng 5 phút, trên 2 GPU. Phần `evaluate` chạy CPU, GTSRB mất khoảng 30–40 phút.

**Thứ tự ưu tiên:** GTSRB → OpenLane-V2 → LISA Light → LISA Sign.

## 5. Luật quyết định (khóa trước khi xem kết quả)
| Kết quả `realized_contrasts.csv` (`bb+track:cn` vs `bb:cn`) | Paper |
|---|---|
| RC-AUC dương với CI > 0 trên ≥ 3/4 dataset (ở ≥ 2/3 backbone) | Method chính: **Anytime track model + learned stopping + pacing** |
| Chỉ dương trên GTSRB hoặc OpenLane | Track model là một đóng góp phụ; câu chuyện chính giữ như phân tích hiện tại |
| Không dương | Giữ paper theo hướng "Learn when to stop, report what you spend", số liệu đã có trong `result/analysis/` |

---

## Cập nhật 8/12 chiều: đổi lần train lại sang **thêm backbone** (branch `feat/more-backbones`)
- **Train thêm 4 frame backbone:** ResNet-50, ConvNeXt-T, ViT-S/16 và DINOv2-S, mỗi backbone 3 seed (17, 29, 42). Đánh giá cùng 3 backbone cũ, tổng cộng **7 backbone**.
- **Bỏ phân tích CI:** `realized_bootstrap: 0` và `nominal_budget_tables: false` (đặt `> 0` / `true` nếu cần lại).
- **Đầu ra mới:** `fig_accuracy_vs_ms.png` (accuracy theo ms thực tế, 7 backbone trên một trục) và `realized_ms.csv`. Cell benchmark đo ms cho cả 7 backbone.
- **Track model:** đã sửa cách lấy mẫu train thành *prefix* (frame 0, k, 2k, ... với stride ngẫu nhiên), khớp với lúc inference. Đây là phần tùy chọn: thêm `,resnet18+track` vào `BACKBONES` nếu còn GPU.
- **Ước lượng thời gian GPU** (từ log cũ, 2× T4): GTSRB khoảng 2–2.5 giờ, OpenLane-V2 khoảng 2 giờ, LISA Light khoảng 30 phút, LISA Sign khoảng 10 phút.
