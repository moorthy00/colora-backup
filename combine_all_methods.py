"""Combine saved evaluation outputs into one comparison file."""
import argparse, json
from pathlib import Path

def read_jsonl(path):
    if not path.exists(): return {}
    return {r["id"]: r for r in (json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip())}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--standard",type=Path,required=True); p.add_argument("--anchored",type=Path,required=True); p.add_argument("--cpfuse",type=Path,required=True); p.add_argument("--out",type=Path,default=Path("all_methods_results.jsonl")); a=p.parse_args()
    standard, anchored, cpfuse = read_jsonl(a.standard), read_jsonl(a.anchored), read_jsonl(a.cpfuse)
    ids=list(dict.fromkeys(list(standard)+list(anchored)+list(cpfuse))); rows=[]
    for i in ids:
        s=standard.get(i,{}); an=anchored.get(i,{}); cp=cpfuse.get(i,{})
        rows.append({"id":i,"task":s.get("task",an.get("task",cp.get("task"))),"prompt":s.get("prompt",an.get("prompt",cp.get("prompt"))),"base":s.get("base"),"base_plus_A1_style":s.get("style"),"base_plus_A2_math":s.get("math"),"merged_A1_plus_A2":s.get("merged"),"anchored":an.get("anchored"),"cp_fuse":cp.get("cp_fuse")})
    a.out.write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in rows)+"\n",encoding="utf-8"); print(f"Saved {len(rows)} rows to {a.out}")
if __name__=='__main__': main()
