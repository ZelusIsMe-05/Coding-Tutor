# datagen: tự sinh coding task bằng Claude Code

Pipeline này làm bước 01–03 của kế hoạch dữ liệu (slide 10): sinh task → chạy test → lọc. Mỗi task là một mini-repo Python có 1 hàm mục tiêu, dependency (intra-class / intra-file / cross-file), unit test và reference steps. Đầu ra có cùng định dạng với `prompt/prompt_elements_final.jsonl`, nên code hội thoại và verifier của repo đọc được trực tiếp.

Phần hội thoại tutor–student và nhãn pass/fail (bước 04–05) **chưa** nằm ở đây, vì nhóm chưa chọn model.

## Cách hoạt động

1. `make_seeds.py` tạo `seeds.jsonl`: 100 "ô seed" cho mỗi người. Mỗi ô cố định chủ đề, method/function, số dependency từng loại, số bước, tính năng Python, loại "bẫy kiến thức" và độ dài module. Các giá trị được trải đều, nên dữ liệu đa dạng nhờ seed, không phụ thuộc vào việc model tự đa dạng.
2. `run_gen.py` gọi Claude Code ở chế độ headless (`claude -p`, Opus 5.5, effort xhigh). Mỗi lượt là **một session mới, sinh 4 task**. Claude đọc `GEN_SPEC.md` và task mẫu `examples/example_001/`, viết từng task, rồi tự chạy validator cho tới khi pass.
3. Sau mỗi lượt, script kiểm tra lại. Task nào hỏng thì Claude được gọi thêm 1 lần để sửa.
4. `validate.py build` gộp các task đạt, lọc trùng và xuất dữ liệu.

Một task chỉ đạt khi:
- reference code pass hết test (chạy 2 lần với 2 hash seed khác nhau);
- thay thân hàm bằng `raise NotImplementedError` thì test fail;
- **lời giải "ngây thơ"** (code một sinh viên viết khi chỉ thấy chữ ký hàm và docstring) cũng fail, tức là task thật sự cần kiến thức của repo;
- mọi dependency khai báo đều có thật, đúng loại và được dùng; hàm không dùng dependency nào mà không khai báo;
- docstring không lộ tên helper private, code chỉ dùng thư viện chuẩn và không có lệnh nguy hiểm.

## Cài đặt (một lần)

```bash
python -m pip install pytest
```

Script tự tìm `claude.exe` trong extension Claude Code của VSCode. Nếu không tìm thấy, thêm `--claude <đường dẫn tới claude.exe>`.

## Chạy

Mọi lệnh chạy từ thư mục `Coding-Tutor`. Người số N (theo `topics.csv`) dùng `--owner N`.

```bash
# Chạy thử 1 lượt (4 task), mở datagen/tasks/ để xem chất lượng
python datagen/run_gen.py --owner 1 --max-batches 1

# Chạy hết 100 seed của mình (khoảng 25 lượt). Ctrl+C để dừng; chạy lại cùng lệnh sẽ tiếp tục
python datagen/run_gen.py --owner 1

# Chỉ xem prompt và lệnh sẽ chạy, không gọi Claude
python datagen/run_gen.py --owner 1 --dry-run

# Sinh lại vài seed cụ thể
python datagen/run_gen.py --task-ids 145 146
```

Nếu chạm giới hạn usage của tài khoản, script đọc giờ reset trong thông báo lỗi (ví dụ "resets 3:10pm"), ngủ tới giờ đó cộng 3 phút rồi chạy tiếp. Nếu thông báo không có giờ reset thì nó đợi 20 phút. Batch nào bị cắt ngang thì task hỏng của batch đó được sửa trước khi sinh batch mới. `--stop-at "YYYY-MM-DD HH:MM"` đặt mốc: sau mốc này không mở phiên Claude mới, và nếu giờ reset rơi sau mốc thì dừng luôn. Muốn dừng êm thì tạo file `state/STOP`. Các tham số liên quan: `--wait-on-error-min`, `--reset-margin-min`, `--max-consecutive-errors`. File `state/run_gen_101_200.cmd` chạy tiếp các task owner 1 còn thiếu (sửa `STOP_AT` trước khi chạy). Mỗi lượt được ghi vào `state/run_log.csv` (thời gian, số turn, chi phí ước tính); log chi tiết của Claude nằm trong `logs/`.

## Kiểm tra và gộp dữ liệu

```bash
python datagen/validate.py check 001             # kiểm tra 1 task
python datagen/validate.py check-all             # kiểm tra mọi task trong datagen/tasks
python datagen/validate.py build                 # gộp và xuất ra datagen/out/
```

`build` tạo:
- `out/prompt_elements_gen.jsonl`: giống `prompt/prompt_elements_final.jsonl`, thêm `task_id`, `owner`, `domain`, `seed`;
- `out/metadata_gen.jsonl`: giống `benchmark/EvoCodeBench-2403/metadata.jsonl` (đường dẫn file, vị trí hàm, dependency, test), cần cho bước post-test sau này;
- `out/report.csv`: trạng thái từng task (pass / fail / duplicate và lý do), kèm thống kê in ra màn hình.

Mỗi người commit thư mục `datagen/tasks/o<N>_*` của mình. Sau đó một người chạy `build` trên bản đã gộp.

## Tuỳ chỉnh

- **Đổi chủ đề hoặc cách chia người:** sửa `topics.csv`, rồi chạy `python datagen/make_seeds.py --force` **trước khi** sinh task, vì task được gắn với seed theo `task_id`.
- **Số seed mỗi người:** `make_seeds.py --per-owner 120`. Cần khoảng 84 task sạch mỗi người, 100 seed là đã có dư ~20%.
- **Kích thước lượt:** `--batch-size 3` hoặc `5`. Mặc định 4 là cân bằng giữa chất lượng và số lần gọi.
- **Quy tắc chất lượng:** sửa `GEN_SPEC.md`. Claude đọc lại file này ở đầu mỗi lượt.

## Cấu trúc

```
datagen/
  GEN_SPEC.md          spec cho Claude (tiếng Anh, vì dữ liệu là tiếng Anh như paper)
  topics.csv           24 chủ đề, 6 chủ đề mỗi người
  make_seeds.py        tạo seeds.jsonl
  seeds.jsonl          500 seed: owner 1 dùng mã số 001-200 (từ 11/12/2026), owner 2-4 giữ o2_001 ... o4_100
  add_seeds.py         thêm seed 101-200 của owner 1 (4 domain mới + bù train)
  run_gen.py           vòng lặp sinh tự động
  validate.py          kiểm tra, gộp, xuất dữ liệu
  examples/example_001 task mẫu (SpellCorrector.suggest)
  tasks/<task_id>/     task Claude sinh ra: meta.json + repo/
  out/                 dữ liệu sau khi build
  state/, logs/        tiến độ và log (không commit)
```
