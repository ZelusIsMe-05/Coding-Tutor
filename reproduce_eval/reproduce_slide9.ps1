# Re-run the evaluation behind slide 9 (CPU only, no GPU, no API).
# Usage, from the Coding-Tutor folder:
#   powershell -ExecutionPolicy Bypass -File reproduce_eval\reproduce_slide9.ps1
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONUTF8 = "1"
$D = "benchmark/EvoCodeBench-2403/metadata.jsonl"

Write-Host "== Pre-test   (slide 9: Recall 45.92 / Pass 21.17)"
python scripts/eval/eval_TOR.py --eval_mode pre-test --data_file $D | Select-String "Avg"

$configs = [ordered]@{
  "vanilla/Meta-Llama-3.1-70B-Instruct" = "62.45 / 34.94"
  "vanilla/gpt-4o"                      = "64.22 / 38.70"
  "self_refine/gpt-4o"                  = "64.04 / 40.58"
  "tree_instruct/gpt-4o"                = "64.34 / 39.82"
  "traver/Meta-Llama-3.1-70B-Instruct"  = "66.79 / 39.32"
  "traver/gpt-4o"                       = "68.78 / 43.73"
}
foreach ($c in $configs.Keys) {
  Write-Host "== $c   (slide 9: Recall / Pass = $($configs[$c]))"
  python scripts/eval/eval_TOR.py --eval_mode post-test --posttest_dir "output/student_posttest/$c" --data_file $D | Select-String "Avg"
}

Write-Host "== Oracle   (slide 9: Recall 74.05 / Pass 51.87)"
python scripts/eval/eval_TOR.py --eval_mode oracle --data_file $D | Select-String "Avg"
