# freerun: chạy hội thoại và train verifier trên GPU thuê/miễn phí

Thư mục này chạy phần sau của pipeline TRAVER/DICT mà không cần GPU riêng hay API trả phí:

```
datagen/ (task)  →  hội thoại tutor–student  →  post-test (unit test chấm Pass/Fail)  →  dữ liệu verifier  →  train verifier  →  AUC
                    run_dialogues.py           posttest.py                            build_verifier_data.py   traver/train_verifier.py   eval_verifier.py
```

Model chạy bằng **Ollama** trên GPU của **Google Colab** (khuyên dùng, nhất là Colab Pro) hoặc **Kaggle** (miễn phí, 2 GPU T4). Các script chỉ gọi model qua API chuẩn OpenAI, nên đổi model chỉ là đổi tên. Cũng có thể trỏ sang vLLM, llama.cpp hay một API khác bằng `--endpoint`.

## Các file

| File | Việc |
|---|---|
| `colab/colab_1_dialogue_posttest.ipynb` | **Colab, bước 1:** bật Ollama, chạy hội thoại + post-test, lưu kết quả lên Google Drive. |
| `colab/colab_2_train_verifier.ipynb` | **Colab, bước 2:** dựng dữ liệu verifier theo cách đánh giá `ours` hoặc `cv5`, train, rồi tính AUC trên mẫu held-out. |
| `kaggle/kaggle_1_dialogue_posttest.ipynb` | Kaggle, bước 1, giống bản Colab. |
| `kaggle/kaggle_2_train_verifier.ipynb` | Kaggle, bước 2. **Cũ:** chia 5 phần kiểu cũ, chưa theo `ours`/`cv5`. Hãy dùng bản Colab. |
| `run_dialogues.py` | Tutor dạy student ở 3 mức trên từng task. Prompt và agent giống `traver/run_base.py`, nhưng chạy nhiều hội thoại song song và tự chạy tiếp nếu bị ngắt. |
| `posttest.py` | Student viết code sau buổi học (mặc định 10 lần). Code được gắn vào mini-repo của task rồi chạy unit test. Thay cho `LM_inference.py`, `process_completion.py` và `parser/pass_k.py`, vốn chỉ dành cho EvoCodeBench. |
| `build_verifier_data.py` | Hội thoại + kết quả post-test → dữ liệu verifier. Gọi `build_model_data` của repo, nên nhãn giống `preprocess_data.py`. `--design ours\|cv5\|both` chia theo `dataset/manifest.csv`. |
| `eval_verifier.py` | Chấm các mẫu held-out bằng verifier đã train. In AUC, MSE và điểm trung bình của mẫu pass/fail. |
| `merge_results.py` | Gộp kết quả tải về (zip hoặc thư mục) vào `output_gen/`. Gộp từng dòng `.jsonl` và không ghi đè. `--dry-run` để xem trước. |
| `make_split.py` | Quản lý `dataset/`: `build` (chép task + kết quả theo domain/split), `bundle ours\|cv5`, `status`. Xem `dataset/README.md`. |
| `mock_server.py` | Server giả, để chạy thử toàn bộ chuỗi trên máy không có GPU. |
| `pack_for_kaggle.py`, `kaggle_run.py`, `auto_pipeline.py` | Đóng gói và điều khiển Kaggle bằng dòng lệnh (upload dataset, chạy notebook, tải kết quả, tự chạy theo lượt). |

## Hai cách đánh giá

Hai cách cùng dùng một bộ 200 task và một bộ hội thoại vanilla:
- `ours`: một verifier học trên 100 task **train**, rồi so vanilla và TRAVER trên 100 task **test**.
- `cv5`: cách của bài báo. Mỗi fold có 40 task; verifier k học trên 4 fold còn lại.

Mọi mẫu của một task nằm cùng một phía. Nhãn được cân bằng trong từng tập train. Dùng checkpoint cuối cùng.

## Chạy trên Colab (khuyên dùng)

**Chuẩn bị một lần:**
- Repo nhóm trên GitHub. Repo riêng tư thì cần thêm một token GitHub chỉ có quyền đọc, lưu trong Colab *Secrets* với tên `GITHUB_TOKEN`.
- Bước 2 cần `HF_TOKEN` (Hugging Face, loại *Read*). Trước đó phải chấp nhận điều khoản ở trang `mistralai/Mistral-7B-v0.1`.
- Kết quả lưu ở Google Drive, thư mục `MyDrive/coding-tutor/`. Nếu Colab ngắt giữa chừng, *Run all* lại và phần đã xong được bỏ qua.

**Bước 1: hội thoại + post-test.** Mở `colab/colab_1_dialogue_posttest.ipynb` trên Colab (*File → Open notebook → GitHub*, hoặc tải file lên).
1. Chọn GPU: A100, L4 hoặc T4. Sửa `REPO_URL` trong ô CONFIG.
2. Chạy thử với `LIMIT = 5`. Bản chạy thử ghi vào `/content/test_output`, không ghi lên Drive. Đọc vài hội thoại và xem tỉ lệ pass từng mức.
3. Chạy thật với `LIMIT = 0` rồi *Run all*. Task đã có hội thoại trong `output_gen/` của repo được bỏ qua.
4. Ô cuối tạo `results_<setting>_<tutor>_<giờ>.zip` trên Drive. Tải về máy và chạy:
   ```bash
   cp -r output_gen output_gen_backup_$(date +%Y%m%d)      # sao lưu trước khi gộp
   python freerun/merge_results.py results_....zip
   python freerun/make_split.py build && python freerun/make_split.py status
   ```
   Sau đó commit `output_gen/` và `dataset/`.

- Dữ liệu train verifier: `TUTOR_MODEL = "qwen2.5:7b-instruct"`, `SPLITS = ["train", "test"]`.
- Tutor khác để so sánh (cách `ours`): đổi `TUTOR_MODEL` và `TUTOR_LABEL`, đặt `SPLITS = ["test"]`.
- Student luôn là `llama3.1:8b`.

**Bước 2: train verifier.** Mở `colab/colab_2_train_verifier.ipynb`.
1. Chọn GPU A100 (L4 cũng được). Đặt `DESIGN = "ours"` hoặc `"cv5"`.
2. Chạy thử với `MAX_STEPS = 20` (vài phút; bản chạy thử tự xóa). Sau đó đặt `MAX_STEPS = 0` để train thật.
3. Model lưu ở `MyDrive/coding-tutor/output/verifier_model/<design>/part<k>/pytorch_model.bin`, đúng chỗ `run_traver.py` đọc. Cạnh đó là `eval.metrics.json` với AUC trên mẫu held-out (0.5 = đoán mò).
4. `cv5` có thể chia nhiều phiên bằng `FOLDS`, ví dụ `[0, 1]` rồi `[2, 3, 4]`.

`train_verifier.py` tự chạy tiếp từ checkpoint trên Drive nếu bị ngắt.

## Chạy thử trên máy (không cần GPU, khoảng 1 phút)

Server giả trả lời bằng câu cố định. Lần chạy này chỉ kiểm tra rằng mọi script chạy được và file ra đúng định dạng; nội dung hội thoại vô nghĩa.

```bash
python -m pip install "openai>=1.55.3,<2" tiktoken tenacity rich prompt_toolkit pytest
python datagen/validate.py build
python freerun/mock_server.py --prompt_element_file datagen/out/prompt_elements_gen.jsonl --ignore_n   # để chạy, mở terminal khác

python freerun/run_dialogues.py --tutor_model mock --student_model mock --endpoint http://127.0.0.1:8008/v1 --limit 3 --output_dir output_test/dialogue
python freerun/posttest.py --student_model mock --endpoint http://127.0.0.1:8008/v1 \
    --dialogue_dir output_test/dialogue/vanilla/mock --output_dir output_test/student_posttest/vanilla/mock
python freerun/build_verifier_data.py --dialogue_dir output_test/dialogue/vanilla \
    --posttest_dir output_test/student_posttest/vanilla --output_dir output_test/verifier_data
```

Post-test chạy code do model viết. Với model thật, hãy chạy trên Colab hoặc Kaggle chứ không chạy trên máy cá nhân.

## Chạy trên Kaggle (miễn phí, chậm hơn)

1. Đóng gói trên máy: `python datagen/validate.py build && python freerun/pack_for_kaggle.py`. Lệnh này tạo `freerun/dist/coding_tutor_bundle.zip`.
2. Tải lên Kaggle: *Datasets → New Dataset*, để **Private**.
3. Import `kaggle/kaggle_1_dialogue_posttest.ipynb`. *Settings*: **GPU T4 x2**, *Internet* **On** (cần xác minh số điện thoại). *Add Input*: chọn dataset vừa tạo.
   - Chạy thử: `LIMIT = 5`.
   - Chạy thật: `LIMIT = 0` → *Save & Run All (Commit)*. Mỗi lần chạy tối đa 12 giờ.
   - Muốn chạy tiếp: tạo version mới và *Add Input* output của version trước.

Có thể dùng dòng lệnh thay giao diện web. Cần `pip install kaggle` và token ở `~/.kaggle/access_token`.
```bash
python freerun/kaggle_run.py upload
python freerun/kaggle_run.py push freerun/kaggle/kaggle_1_dialogue_posttest.ipynb --set LIMIT=0
python freerun/kaggle_run.py status coding-tutor-dialogue
python freerun/kaggle_run.py output coding-tutor-dialogue     # tải về kaggle_output/, rồi merge_results.py
python freerun/kaggle_run.py quota
```

## Chọn model

- **Student** giữ cố định (`llama3.1:8b`) cho mọi thí nghiệm. Nếu đổi student, kết quả giữa các tutor không còn so sánh được.
- **Tutor** phải thuộc các **họ model khác nhau** (yêu cầu của thầy), không phải hai phiên bản của cùng một họ. Không dùng Llama làm tutor vì student đã là Llama.
- Để ý **tỉ lệ pass từng mức**: `posttest.py` và `build_verifier_data.py` đều in ra con số này.
  - Cần có cả pass lẫn fail, lý tưởng là low < med < high.
  - Mức nào gần 0% hoặc gần 100% thì verifier học được rất ít.
- Model "suy nghĩ" (in ra `<think>...</think>`): phần suy nghĩ được tự bỏ đi, nhưng vẫn tính vào giới hạn 300 token mỗi lượt nói. Nên dùng bản instruct thường.
- **Verifier:** `mistralai/Mistral-7B-v0.1` (như bài báo), một verifier dùng chung cho mọi tutor.

## Khác với cài đặt của bài báo

- Post-test cho student viết tối đa 2048 token (`LM_inference.py` gốc: 500). Model chat hay chép lại code xung quanh trước khi viết thân hàm. Với 500 token, câu trả lời bị cắt và bị tính fail oan.
- Nhãn được cân bằng trong từng tập train, không cân bằng chung một lần như bài báo. Mẫu được chia theo task.

## Thay đổi trong code gốc (`traver/`)

Các thay đổi đều nhỏ và giữ nguyên cách chạy cũ:
- `utils/make_prompt.py`: sửa lỗi import khiến `run_base.py` không chạy được.
- `chatarena/backends/openai_vllm.py`:
  - thử lại khi server lỗi tạm thời;
  - xin thêm câu trả lời nếu server bỏ qua `n` (Ollama làm vậy);
  - bỏ khối `<think>`.
- `train_verifier.py`, `verifier/model_utils.py`:
  - chạy được bằng một tiến trình `python` thường (`--local_rank -1`);
  - giữ tham số LoRA ở fp32 khi dùng `--fp16`;
  - `--save_trainable_only true` chỉ lưu LoRA + đầu chấm điểm (vài MB);
  - tự chạy tiếp từ checkpoint.

## Trạng thái

- **Đã chạy thật** (Kaggle, qwen2.5:7b-instruct / llama3.1:8b): 300 hội thoại vanilla của task 001–100, tất cả đã có post-test.
- **Chưa chạy thật:**
  - hai notebook Colab (cú pháp đã kiểm tra);
  - train verifier.

  Lần chạy đầu với `LIMIT = 5` và `MAX_STEPS = 20` chính là lần kiểm tra.
- **Chưa làm:**
  - bước TRAVER (`traver/run_traver.py`);
  - đo Recall@k và TOR.
