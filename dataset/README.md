# dataset: 10 domain, mỗi domain có train và test

Mục tiêu: 10 domain × (10 task train + 10 task test) = 200 task. Mã task là số thứ tự `001`–`200`, dùng chung một mã ở mọi nơi: `dataset/`, `datagen/tasks/`, `datagen/seeds.jsonl`.

## Hai cách đánh giá dùng chung dữ liệu này

| | Verifier học trên | TRAVER chạy và so với vanilla trên |
|---|---|---|
| **ours** (cách nhóm) | 1 verifier, học từ hội thoại vanilla của 100 task train | 100 task test |
| **cv5** (cách tác giả, 5-fold) | 5 verifier, verifier k học từ 4 fold còn lại (160 task) | fold k (40 task), gộp lại đủ 200 task |

Fold được chia theo mã task, không nhìn kết quả pass/fail. Trong mỗi nhóm (domain, split), task thứ j theo mã vào fold j mod 5. Vì vậy mỗi fold có 2 task train + 2 task test của mọi domain. 100 task test được chấm theo cả hai cách, nên so sánh được hai cách trên cùng bộ task.

## Cấu trúc

```
dataset/
├── manifest.csv            task_id, domain, split, fold  (nguồn duy nhất của việc chia)
├── README.md
├── tokenization/
│   ├── train/
│   │   ├── tasks.csv       task_id, fold, namespace, kind
│   │   ├── tasks/001/...   repo + meta.json của từng task
│   │   └── output/
│   │       ├── dialogue/vanilla/<tutor>/<mức>/simulated_dialogs.jsonl (+ .json)
│   │       └── student_posttest/vanilla/<tutor>/<mức>/final/...  + summary.json
│   └── test/               cùng cấu trúc
├── ngram_models/ ... (đủ 10 domain)
```

Cây này để xem và kiểm tra theo domain. Khi chạy (Kaggle), dùng bundle: một folder phẳng có `tasks/`, `tasks.csv`, `out/` (prompt_elements_gen.jsonl, metadata_gen.jsonl, seeds.jsonl) và `output/`.
- `bundle ours` tạo `bundles/ours/train` và `bundles/ours/test`.
- `bundle cv5` tạo `bundles/cv5`: 200 task, kèm `namespaces.json` có 5 `part_lists` đúng định dạng code của tác giả. Truyền file này cho `build_verifier_data.py --namespace_file` và `run_traver.py --namespace_file`.

Kết quả TRAVER và kết quả của các tutor khác không để trong `dataset/`, mà để ở folder kết quả riêng.

## Quy tắc

1. **`manifest.csv` chỉ được thêm dòng, không sửa dòng cũ.** Task đã vào train/test và fold nào thì ở đó mãi. Lệnh `assign` từ chối nếu có ai cố chuyển task sang phía bên kia. Việc chia không phụ thuộc seed ngẫu nhiên nào.
2. **Không rò rỉ dữ liệu.**
   - Cách ours: verifier không bao giờ học từ hội thoại của test.
   - Cách cv5: verifier k không bao giờ học từ fold k.
   - Luôn chia theo task, không theo câu: mọi câu tutor của một task (cả 3 mức) đi cùng nhau.
3. **`datagen/tasks/` và `output_gen/` là bản gốc.** Script sinh task và Kaggle vẫn ghi vào đó. `dataset/` và `bundles/` là bản sao dựng lại bằng lệnh bên dưới, nên **đừng sửa tay trong đó**.

## Lệnh

```bash
python freerun/make_split.py status                 # số task đã có / đã gán, theo domain và fold
python freerun/make_split.py build                  # dựng lại dataset/<domain>/{train,test}/ từ bản gốc
python freerun/make_split.py bundle ours            # bundles/ours/{train,test}
python freerun/make_split.py bundle cv5             # bundles/cv5 + namespaces.json
python freerun/make_split.py assign train 201       # gán task mới (fold tự xoay vòng trong nhóm)
```

Chạy `build` lại mỗi khi có task mới, hoặc khi có hội thoại mới tải về từ Kaggle vào `output_gen/`.

## Hiện trạng (13/12/2026)

| | Task đã có / mục tiêu | Theo domain | Hội thoại vanilla Qwen | Student pass (low / med / high) |
|---|---|---|---|---|
| train | 76 / 100 | annotation_corpora, text_retrieval: 8; morphology, ngram_models, string_similarity, tokenization: 9; 4 domain mới: 6 mỗi domain | 120 (chỉ task 061–100) | 5 / 5 / 7 |
| test | 100 / 100 | 10 mỗi domain | 180 (chỉ task 001–060) | 5 / 7 / 16 |

- 4 domain mới: text_classification, sequence_labeling, vector_semantics, nlp_evaluation.
- Seed của task 101–200 tạo bằng `datagen/add_seeds.py`.
- 76 task từ 101 trở lên đã sinh xong, đều pass, nhưng chưa có hội thoại vanilla.
- Test đã đủ. Còn 24 task train chưa sinh, chia theo quota (mỗi phiên 4 task tốn khoảng 15–25% quota 5 giờ, tối đa 3 phiên mỗi cửa sổ):
  - đợt 2 (còn lại): 157–160, 161 162 183 184
  - đợt 3: 167–170, 175–178, 185–188
  - đợt 4: 197–200

  Mỗi phiên chạy `python datagen/run_gen.py --task-ids <4 id> --max-batches 1 --max-consecutive-errors 1`.
- Hiện cv5 chưa đều (các fold có 36/36/36/38/30 task). Khi đủ 200 task, mỗi fold có 40.
