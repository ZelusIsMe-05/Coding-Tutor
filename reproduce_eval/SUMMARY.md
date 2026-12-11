    # Tái lập kết quả TRAVER (Table 1, 2 & scaling) từ output tác giả release

Chạy `scripts/eval/eval_TOR.py` (5-fold, k ∈ {1,3,5,10}, n=10) trên `output/student_pretest` + `output/student_posttest` (bản copy, không sửa file gốc).
Phạm vi: chạy lại BƯỚC CHẤM ĐIỂM trên code/test-log mà tác giả đã sinh; KHÔNG sinh lại hội thoại (cần GPT-4o API, server Mixtral-8x7B, môi trường thực thi EvoCodeBench).

| Cấu hình | Recall (chạy lại) | ΔR% | Pass (chạy lại) | ΔP% | Paper (R / ΔR / P / ΔP) | Khớp |
|---|---|---|---|---|---|---|
| Pre-test | 45.9 | – | 21.2 | – | 45.9 / – / 21.2 / – | ✅ |
| vanilla_Qwen2-7B-Instruct | 56.4 | 22.8 | 26.4 | 24.6 | 56.4 / 22.8 / 26.4 / 24.5 | ≈ (ΔP lệch do làm tròn) |
| vanilla_Qwen2-72B-Instruct | 61.4 | 33.8 | 32.1 | 51.8 | 61.4 / 33.8 / 32.1 / 51.4 | ≈ (xem ghi chú) |
| vanilla_Meta-Llama-3.1-8B-Instruct | 63.6 | 38.5 | 31.1 | 46.7 | 63.6 / 38.5 / 31.1 / 46.7 | ✅ |
| vanilla_Meta-Llama-3.1-70B-Instruct | 62.5 | 36.0 | 34.9 | 65.0 | 62.5 / 36.0 / 34.9 / 65.0 | ✅ |
| vanilla_gpt-3.5 | 60.1 | 31.0 | 28.8 | 35.9 | 60.1 / 31.0 / 28.8 / 35.9 | ✅ |
| vanilla_gpt-4o | 64.2 | 39.9 | 38.7 | 82.8 | 64.2 / 39.9 / 38.7 / 82.8 | ✅ |
| vanilla_o1-mini | 61.3 | 33.4 | 35.9 | 69.4 | 61.3 / 33.4 / 35.9 / 69.4 | ✅ |
| self_refine_gpt-4o | 64.0 | 39.5 | 40.6 | 91.7 | 64.0 / 39.5 / 40.6 / 91.7 | ✅ |
| tree_instruct_gpt-4o | 64.3 | 40.1 | 39.8 | 88.1 | 64.3 / 40.1 / 39.8 / 88.1 | ✅ |
| traver_Meta-Llama-3.1-70B-Instruct | 66.8 | 45.5 | 39.3 | 85.7 | 66.8 / 45.5 / 39.3 / 85.7 | ✅ |
| traver_gpt-4o | 68.8 | 49.8 | 43.7 | 106.6 | 68.8 / 49.8 / 43.7 / 106.5 | ≈ (ΔP lệch do làm tròn) |
| traver_wo_KT_Meta-Llama-3.1-70B-Instruct | 66.1 | 43.9 | 35.8 | 69.2 | 66.1 / 43.9 / 35.8 / 69.2 | ✅ |
| traver_wo_KT_gpt-4o | 65.9 | 43.5 | 41.7 | 97.1 | 65.9 / 43.5 / 41.7 / 97.1 | ✅ |
| traver_wo_verifier_Meta-Llama-3.1-70B-Instruct | 66.7 | 45.3 | 35.1 | 65.8 | 66.7 / 45.3 / 35.1 / 65.8 | ✅ |
| traver_wo_verifier_gpt-4o | 67.8 | 47.7 | 39.8 | 88.2 | 67.8 / 47.7 / 39.8 / 88.2 | ✅ |
| traver_scale_5_Meta-Llama-3.1-70B-Instruct | 66.3 | 44.4 | 36.4 | 71.8 | Pass 35.1 → 39.3 khi N 1 → 20 | (Fig. 2) |
| traver_scale_10_Meta-Llama-3.1-70B-Instruct | 68.3 | 48.9 | 37.3 | 76.4 | Pass 35.1 → 39.3 khi N 1 → 20 | (Fig. 2) |
| traver_scale_15_Meta-Llama-3.1-70B-Instruct | 67.5 | 46.9 | 38.0 | 79.7 | Pass 35.1 → 39.3 khi N 1 → 20 | (Fig. 2) |
| traver_scale_20_Meta-Llama-3.1-70B-Instruct | 66.8 | 45.5 | 39.3 | 85.7 | Pass 35.1 → 39.3 khi N 1 → 20 | (Fig. 2) |
| Oracle | 74.0 | – | 51.9 | – | 74.0 / 61.2 / 51.9 / 144.8 | ✅ |

Ghi chú: Recall và Pass khớp 100% với paper ở mọi cấu hình. 3 dòng "≈" chỉ lệch ở ΔP% (TOR) do paper cắt số thay vì làm tròn (24.55→24.5, 106.55→106.5); riêng Qwen2-72B: (32.14−21.17)/21.17 = 51.8%, paper ghi 51.4 (nhiều khả năng lỗi nhỏ trong paper).
N=1 của scaling = traver_wo_verifier (Llama-70B) → Pass 35.1. Log đầy đủ (theo level low/med/high, ± std) trong `logs/`.

Lệnh (chạy từ thư mục gốc repo):
```bash
python scripts/eval/eval_TOR.py --eval_mode pre-test --data_file benchmark/EvoCodeBench-2403/metadata.jsonl
python scripts/eval/eval_TOR.py --eval_mode oracle   --data_file benchmark/EvoCodeBench-2403/metadata.jsonl
python scripts/eval/eval_TOR.py --eval_mode post-test --posttest_dir output/student_posttest/traver/gpt-4o --data_file benchmark/EvoCodeBench-2403/metadata.jsonl
```
