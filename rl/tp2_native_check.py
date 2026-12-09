import os, torch, torch.distributed as dist
dist.init_process_group("nccl"); r=dist.get_rank(); torch.cuda.set_device(r)
from liger_cute_kernels.configuration import configure, FusedLinearCrossEntropyConfig as C
from liger_kernel.ops.fused_linear_scaled_cross_entropy import LigerFusedLinearScaledCrossEntropyTPFunction as F
from megatron.rl.rl_utils import vocab_parallel_selective_log_softmax as native
H,V,T=4096,151936,int(os.environ.get("T","16384")); Vl=V//2; g=dist.group.WORLD
configure(process_groups={"tp":g}, flsce=C(max_tokens=T,hidden_size=H,local_vocab_size=Vl,group="tp"))
torch.manual_seed(0); x=(torch.randn(T,H,device="cuda")*0.5).bfloat16(); W=(torch.randn(V,H,device="cuda")*0.02).bfloat16(); y=torch.randint(V,(T,),device="cuda")
w=W[r*Vl:(r+1)*Vl].contiguous(); go=torch.randn(T,device="cuda")
ref_x=x.float().requires_grad_(); ref=torch.log_softmax(ref_x@W.float().t(),-1).gather(1,y[:,None])[:,0]; ref.backward(go)
a=x.clone().requires_grad_(); wl=w.clone().requires_grad_(); lp=-F.apply(a,wl,y,g); lp.backward(go)
def nat(xx,ww):
    lg=(xx@ww.t()).view(1,T,Vl); return native(lg,y.view(1,T),g).view(T)
b=x.clone().requires_grad_(); wn=w.clone().requires_grad_(); ln=nat(b,wn); ln.backward(go); dist.all_reduce(b.grad)
e=lambda u,v:(u.float()-v.float()).abs().max().item()
if r==0: print(f"TP2 T={T} logprob err liger {e(lp,ref):.4f} native {e(ln,ref):.4f} | dx err liger {e(a.grad,ref_x.grad):.4f} native {e(b.grad,ref_x.grad):.4f} | dW err liger-vs-native {e(wl.grad,wn.grad):.4f} (|dW| max {wn.grad.abs().max().item():.3f})")
def tm(fn,n=10):
    for _ in range(3): fn()
    torch.cuda.synchronize(); s=torch.cuda.Event(True); t=torch.cuda.Event(True); s.record()
    for _ in range(n): fn()
    t.record(); torch.cuda.synchronize(); return s.elapsed_time(t)/n
def trL(): a.grad=None; wl.grad=None; (-F.apply(a,wl,y,g)).backward(go)
def trN(): b.grad=None; wn.grad=None; nat(b,wn).backward(go)
with torch.no_grad(): fL=tm(lambda: F.apply(x,w,y,g)); fN=tm(lambda: nat(x,w))
tL=tm(trL); tN=tm(trN)
if r==0: print(f"TP2 T={T} nograd liger {fL:.2f} ms native {fN:.2f} ms | train liger {tL:.2f} ms native {tN:.2f} ms")
dist.destroy_process_group()
