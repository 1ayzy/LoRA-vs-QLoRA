"""Evaluate GPU-trained adapters without training. Native FP16/NF4 or common FP32."""
import argparse
import csv
import gc
import json
import math
import hashlib
import importlib.metadata as md
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from input_data import sha256

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT/'config.json').read_text())


def check_artifacts():
    paths = {'config':'config.json','initial_adapter_config':'initial_adapter/adapter_config.json','initial_adapter_weights':'initial_adapter/adapter_model.safetensors','train_ids':'inputs/train_ids.npy','epoch_order':'inputs/epoch_order.npy'}
    actual = {k:sha256(ROOT/v) for k,v in paths.items()}
    if sha256(ROOT/'base/model.safetensors') != CFG['base_sha256']:
        raise ValueError('Base mismatch')
    for name in ('lora_t4','qlora_t4'):
        run = json.loads((ROOT/name/'run.json').read_text())
        if run['input_sha256'] != actual or run['base_sha256'] != CFG['base_sha256'] or run['adapter_sha256'] != sha256(ROOT/name/'adapter/adapter_model.safetensors') or run['steps'] != 128 or run['run_type'] != 'full':
            raise ValueError(f'Run mismatch: {name}')
    from safetensors.torch import load_file
    initial = load_file(str(ROOT/'initial_adapter/adapter_model.safetensors'))
    if any(torch.count_nonzero(v).item() for k,v in initial.items() if '.lora_B.' in k):
        raise ValueError('Initial adapter is not a zero correction')
    return actual


def batch_metrics(logits, targets):
    if logits.shape[:-1] != targets.shape:
        raise ValueError('Logit/target mismatch')
    nll = F.cross_entropy(logits.float().transpose(1,2), targets, reduction='none')
    pred = logits.argmax(dim=-1)
    if not torch.isfinite(nll).all():
        raise FloatingPointError('Non-finite NLL')
    return nll, pred


def evaluate_model(model, blocks, device, batch_size, native, token_csv, example_csv, tokenizer, row_ids):
    total, n, correct = 0., 0, 0
    model.eval()
    with token_csv.open('w', newline='', encoding='utf-8') as tf, example_csv.open('w', newline='', encoding='utf-8') as ef, torch.inference_mode():
        tw, ew = csv.writer(tf), csv.writer(ef)
        tw.writerow(['example_index','source_row','position','target_id','predicted_id','target_piece','predicted_piece','nll','correct'])
        ew.writerow(['example_index','source_row','target_tokens','mean_nll','top1_accuracy','text'])
        for start in range(0,len(blocks),batch_size):
            data = torch.as_tensor(blocks[start:start+batch_size],dtype=torch.long,device=device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=native):
                logits = model(input_ids=data[:,:-1],use_cache=False).logits
            targets = data[:,1:]
            nll, pred = batch_metrics(logits,targets)
            loss, guesses, gold = nll.cpu().double().numpy(), pred.cpu().numpy(), targets.cpu().numpy()
            total += float(loss.sum()); n += gold.size; correct += int((guesses==gold).sum())
            for i,(l,p,g) in enumerate(zip(loss,guesses,gold)):
                idx = start+i; row = row_ids[idx]
                ew.writerow([idx,row,len(g),float(l.mean()),float((p==g).mean()),tokenizer.decode(g.tolist())])
                for pos,(a,b,c) in enumerate(zip(g,p,l)):
                    tw.writerow([idx,row,pos,int(a),int(b),tokenizer.id_to_piece(int(a)),tokenizer.id_to_piece(int(b)),float(c),int(a==b)])
    return dict(examples=len(blocks),target_tokens=n,loss=total/n,perplexity=math.exp(total/n),top1_accuracy=correct/n)


def main():
    import sentencepiece as spm
    from train_skebob_qlora import load_adapter
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['native','common-fp32'],default='native')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--data',type=Path,default=ROOT/'evaluation_data')
    p.add_argument('--out',type=Path,default=ROOT/'evaluation_results')
    args=p.parse_args()
    if args.batch_size<1 or (args.device=='cuda' and not torch.cuda.is_available()) or (args.mode=='native' and args.device!='cuda'):
        p.error('Native evaluation requires CUDA; common-fp32 also supports CPU')
    check_artifacts()
    torch.manual_seed(CFG['seed'])
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    native=args.mode=='native'
    manifest=json.loads((args.data/'manifest.json').read_text())
    if manifest['dataset_revision'] != CFG['dataset_revision'] or manifest['model_revision'] != CFG['base_revision'] or manifest['train_sha256'] != sha256(ROOT/'inputs/train_ids.npy'):
        raise ValueError('Data manifest mismatch')
    tok=args.data/'tokenizer.model'
    if sha256(tok)!=CFG['tokenizer_sha256']:
        raise ValueError('Tokenizer mismatch')
    tokenizer=spm.SentencePieceProcessor(model_file=str(tok))
    sets={}
    seen={tuple(map(int,r)) for r in np.load(ROOT/'inputs/train_ids.npy',allow_pickle=False)}
    for split in ('validation','test'):
        path=args.data/f'{split}_ids.npy'; rows=args.data/f'{split}_rows.csv'; m=manifest['splits'][split]
        if sha256(path)!=m['ids_sha256'] or sha256(rows)!=m['rows_sha256']:
            raise ValueError('Held-out file checksum mismatch')
        blocks=np.load(path,allow_pickle=False)
        if blocks.dtype.kind not in 'iu' or blocks.shape!=(m['examples'],CFG['targets_per_example']+1) or not len(blocks) or not np.all(blocks[:,0]==CFG['bos_token_id']) or np.any(blocks<0) or np.any(blocks>=CFG['vocab_size']):
            raise ValueError('Invalid data shape or tokens')
        for b in blocks:
            t=tuple(map(int,b))
            if t in seen: raise ValueError('Repeated block across or inside splits')
            seen.add(t)
        with rows.open(newline='') as f:
            row_data=list(csv.DictReader(f))
        if [int(r['example_index']) for r in row_data]!=list(range(len(blocks))):
            raise ValueError('Source row map mismatch')
        sets[split]=(blocks,[int(r['upstream_row_0based']) for r in row_data])
    out=args.out/args.mode
    out.mkdir(parents=True,exist_ok=False)
    results=[]
    variants=[('base',ROOT/'initial_adapter',False),('lora',ROOT/'lora_t4/adapter',False),('qlora',ROOT/'qlora_t4/adapter',native)]
    for name,folder,nf4 in variants:
        model=load_adapter(folder,args.device,torch.float16 if native else torch.float32,nf4=nf4).eval()
        # Verify actual loaded tensors against saved PEFT checkpoint.
        from peft.utils import get_peft_model_state_dict
        from safetensors.torch import load_file
        expected=load_file(str(folder/'adapter_model.safetensors'))
        actual=get_peft_model_state_dict(model,save_embedding_layers=False)
        if actual.keys()!=expected.keys() or any(not torch.equal(actual[k].detach().cpu(),v) for k,v in expected.items()):
            raise ValueError(f'Adapter load mismatch: {name}')
        del actual,expected
        for split,(blocks,rows) in sets.items():
            record=evaluate_model(model,blocks,args.device,args.batch_size,native,out/f'{name}_{split}_tokens.csv',out/f'{name}_{split}_examples.csv',tokenizer,rows)
            record=dict(method=name,split=split,base_precision='NF4' if nf4 else ('FP16' if native else 'FP32'),**record)
            results.append(record); print(record,flush=True)
        del model; gc.collect()
        if args.device=='cuda': torch.cuda.empty_cache()
    with (out/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
    versions={k:md.version(k) for k in ['torch','transformers','peft','accelerate','numpy','safetensors','sentencepiece']+(['bitsandbytes'] if native else [])}
    (out/'run.json').write_text(json.dumps(dict(mode=args.mode,device=args.device,gpu=torch.cuda.get_device_name() if args.device=='cuda' else None,cuda=torch.version.cuda,batch_size=args.batch_size,versions=versions,manifest_sha256=sha256(args.data/'manifest.json'),base_sha256=CFG['base_sha256'],adapter_sha256={name:sha256(folder/'adapter_model.safetensors') for name,folder,_ in variants},metrics=results),indent=2)+'\n')

if __name__=='__main__':
    main()
