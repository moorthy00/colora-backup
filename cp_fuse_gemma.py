"""Simple CP-Fuse-style decoding for safe comparison experiments."""
import argparse, json
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

def main():
    p=argparse.ArgumentParser(); p.add_argument('--base',type=Path,required=True); p.add_argument('--merged',type=Path,required=True)
    p.add_argument('--prompts',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--max-new-tokens',type=int,default=64)
    a=p.parse_args(); q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    tok=AutoTokenizer.from_pretrained(a.base,local_files_only=True)
    base=AutoModelForCausalLM.from_pretrained(a.base,local_files_only=True,device_map={'':0},dtype=torch.bfloat16,attn_implementation='eager',quantization_config=q)
    model=PeftModel.from_pretrained(base,a.merged,adapter_name='merged',is_trainable=False); model.eval()
    rows=[]
    for line in a.prompts.read_text(encoding='utf-8').splitlines():
        if not line.strip(): continue
        row=json.loads(line); enc=tok.apply_chat_template([{'role':'user','content':row['prompt']}],tokenize=True,add_generation_prompt=True,return_tensors='pt'); ids=(enc.input_ids if hasattr(enc,'input_ids') else enc).to('cuda'); gen=ids.clone()
        for _ in range(a.max_new_tokens):
            model.set_adapter('merged')
            with torch.autocast('cuda',dtype=torch.bfloat16): merged=model(input_ids=gen,use_cache=False).logits[:,-1,:].float()
            with model.disable_adapter():
                with torch.autocast('cuda',dtype=torch.bfloat16): anchor=model(input_ids=gen,use_cache=False).logits[:,-1,:].float()
            token=((merged+anchor)/2).argmax(dim=-1,keepdim=True); gen=torch.cat([gen,token],dim=-1)
            if token.item()==tok.eos_token_id: break
        fused=tok.decode(gen[0,ids.shape[1]:],skip_special_tokens=True).strip()
        rows.append({**row,'cp_fuse':fused}); print('Evaluated',row.get('id',len(rows)),flush=True)
    a.out.write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in rows)+'\n',encoding='utf-8'); print('Saved',len(rows),'rows to',a.out)
if __name__=='__main__': main()
