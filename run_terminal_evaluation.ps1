$python = Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
$base = Join-Path $env:USERPROFILE '.cache\huggingface\hub\models--google--gemma-2-2b-it\snapshots\299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8'
& $python evaluate_saved_gemma.py --base $base --adapters .\gemma_extended_run\adapters --prompts .\terminal_prompts.jsonl --out .\terminal_evaluation.jsonl
