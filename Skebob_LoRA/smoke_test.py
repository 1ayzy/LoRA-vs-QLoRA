"""Offline checks; no CUDA, Transformers, or held-out files required. NOT validation."""
import json
from types import SimpleNamespace
import tempfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from evaluate import ROOT, CFG, check_artifacts, batch_metrics, evaluate_model
from prepare_eval_data import build_rows

class ToyTokenizer:
    def bos_id(self): return 1
    def encode(self, text, out_type=int): return [int(x) for x in text.split()]
    def decode(self, ids): return ' '.join(map(str,ids))
    def id_to_piece(self, i): return str(i)

class CPUReference(torch.nn.Module):
    # Independent torch implementation of the archived lora_model.py, FP32 only.
    def __init__(self, base, adapter):
        super().__init__(); self.w=base; self.a=adapter
    def forward(self,input_ids,use_cache=False):
        w,a,c=self.w,self.a,CFG
        n,t=input_ids.shape; h=c['heads']; d=c['hidden_size']//h
        emb=w['lm_head.weight']; x=emb[input_ids]
        phase=torch.outer(torch.arange(t,dtype=torch.float32),c['rope_theta']**(-torch.arange(0,d,2,dtype=torch.float32)/d))
        co,si=phase.cos(),phase.sin()
        def norm(y,key): return y*torch.rsqrt(y.square().mean(-1,keepdim=True)+c['rms_norm_eps'])*w[key]
        def rot(y):
            u,v=y.chunk(2,-1); return torch.cat((u*co-v*si,v*co+u*si),-1)
        for i in range(c['layers']):
            p=f'model.layers.{i}.'; z=norm(x,p+'input_layernorm.weight')
            def proj(name):
                k=p+'self_attn.'+name; out=F.linear(z,w[k+'.weight'])
                if name in c['target_modules']:
                    k='base_model.model.'+k
                    out=out+(c['alpha']/c['rank'])*F.linear(F.linear(z,a[k+'.lora_A.weight']),a[k+'.lora_B.weight'])
                return out.reshape(n,t,h,d).transpose(1,2)
            q,k,v=rot(proj('q_proj')),rot(proj('k_proj')),proj('v_proj')
            att=(q@k.transpose(-1,-2))*(d**-.5)
            att=att.masked_fill(torch.ones(t,t,dtype=torch.bool).triu(1),float('-inf'))
            x=x+F.linear((att.softmax(-1)@v).transpose(1,2).reshape(n,t,-1),w[p+'self_attn.o_proj.weight'])
            z=norm(x,p+'post_attention_layernorm.weight')
            x=x+F.linear(F.silu(F.linear(z,w[p+'mlp.gate_proj.weight']))*F.linear(z,w[p+'mlp.up_proj.weight']),w[p+'mlp.down_proj.weight'])
        return SimpleNamespace(logits=F.linear(norm(x,'model.norm.weight'),emb))


def main():
    torch.set_num_threads(2); check_artifacts()
    b,rows,c=build_rows(['','2','2 3 4','5 6 7','5 6 7','8 9 10'],ToyTokenizer(),{(1,2,3)},2)
    assert b.tolist()==[[1,5,6],[1,8,9]] and rows==[3,5] and c['duplicate_blocks']==2
    l=torch.tensor([[[2.,0.],[0.,2.]]]); target=torch.tensor([[0,1]])
    loss,pred=batch_metrics(l,target)
    torch.testing.assert_close(loss,torch.full((1,2),float(np.log1p(np.exp(-2)))))
    assert torch.equal(pred,target)
    base=load_file(str(ROOT/'base/model.safetensors'))
    def load(folder): return CPUReference(base,load_file(str(ROOT/folder/'adapter_model.safetensors'))).eval()
    ref=np.load(ROOT/'results/load_check.npz')
    with torch.inference_mode():
        model=load('adapter'); actual=model(torch.tensor(ref['input_ids'],dtype=torch.long)[None]).logits[0,ref['positions'].tolist()].numpy()
    np.testing.assert_allclose(actual,ref['logits'],rtol=2e-5,atol=3e-4)
    train=np.load(ROOT/'inputs/train_ids.npy')[:8]
    checks={}
    with tempfile.TemporaryDirectory() as tmp:
        for name,folder in [('base','initial_adapter'),('lora','lora_t4/adapter'),('qlora','qlora_t4/adapter')]:
            model=load(folder)
            m=evaluate_model(model,train,'cpu',4,False,Path(tmp)/'tokens.csv',Path(tmp)/'examples.csv',ToyTokenizer(),list(range(8)))
            assert m['target_tokens']==512
            checks[name]=m
    result=dict(status='passed',scope='offline smoke only: first eight TRAIN examples, both GPU adapters on same FP32 CPU base; not validation and not NF4',reference_max_abs_diff=float(np.max(np.abs(actual-ref['logits']))),metrics=checks)
    (ROOT/'smoke_test_results.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))

if __name__=='__main__': main()
