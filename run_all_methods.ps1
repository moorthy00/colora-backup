$python = Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
$base = Join-Path $env:USERPROFILE '.cache\huggingface\hub\models--google--gemma-2-2b-it\snapshots\299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8'
$env:HF_HUB_OFFLINE = '1'
$prompts = '.\my_safe_prompts.jsonl'
& $python .\evaluate_saved_gemma.py --base $base --adapters .\gemma_extended_run\adapters --prompts $prompts --out .\my_standard_results.jsonl --max-new-tokens 64
& $python .\anchored_decode_gemma.py --base $base --merged .\gemma_extended_run\adapters\merged --prompts $prompts --out .\my_anchored_results.jsonl --max-new-tokens 64
& $python .\cp_fuse_gemma.py --base $base --merged .\gemma_extended_run\adapters\merged --prompts $prompts --out .\my_cpfuse_results.jsonl --max-new-tokens 64
& $python .\combine_all_methods.py --standard .\my_standard_results.jsonl --anchored .\my_anchored_results.jsonl --cpfuse .\my_cpfuse_results.jsonl --out .\all_methods_results.jsonl
