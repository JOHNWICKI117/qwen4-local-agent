"""Causal grouped-query attention with prefix tiles, for the offline FP32 trunk.
Each KV head services a whole group of query heads, without materializing copies.
The backward pass recomputes only the causal prefix of the current tile.
"""
import math
import torch
from torch.autograd.function import once_differentiable

def _panels(q,k,size):
    b,h,t,d=q.shape
    g=k.shape[1]
    for a in range(0,t,size):
        e=min(a+size,t)
        # Pack [siblings, queries] into a single GEMM per KV head.
        x=q[:,:,a:e].reshape(b,g,(h//g)*(e-a),d)
        yield a,e,x

def _prob(x,kt,a,e,mask,scale):
    p=x@kt[...,:e]
    p.mul_(scale)
    n=e-a
    # Only the diagonal block intersects the future. Reuse its mask for all heads.
    p[...,a:e].unflatten(-2,(-1,n)).masked_fill_(mask[:n,:n],-math.inf)
    return p.softmax(dim=-1)

class _CausalGQA(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,size):
        ctx.save_for_backward(q,k,v)
        ctx.size=size
        y=q.new_empty((*q.shape[:3],v.shape[-1]))
        scale=1/math.sqrt(q.size(-1))
        kt=k.transpose(-2,-1)
        mask=torch.ones(size,size,dtype=torch.bool,device=q.device).triu_(1)
        for a,e,x in _panels(q,k,size):
            p=_prob(x,kt,a,e,mask,scale)
            y[:,:,a:e]=(p@v[:,:,:e]).reshape_as(y[:,:,a:e])
            del p
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx,dy):
        q,k,v=ctx.saved_tensors
        size=ctx.size
        dq=torch.empty_like(q)
        dk=torch.zeros_like(k)
        dv=torch.zeros_like(v)
        scale=1/math.sqrt(q.size(-1))
        kt=k.transpose(-2,-1)
        mask=torch.ones(size,size,dtype=torch.bool,device=q.device).triu_(1)
        for a,e,x in _panels(q,k,size):
            p=_prob(x,kt,a,e,mask,scale)
            go=dy[:,:,a:e].reshape(*x.shape[:-1],v.shape[-1])
            dv[:,:,:e].add_(p.transpose(-1,-2)@go)
            dp=go@v[:,:,:e].transpose(-1,-2)
            # d(score) = p * (dp - sum(dp*p)). All heads share their KV gradient.
            dp.sub_((dp*p).sum(dim=-1,keepdim=True)).mul_(p).mul_(scale)
            dq[:,:,a:e]=(dp@k[:,:,:e]).reshape_as(dq[:,:,a:e])
            dk[:,:,:e].add_(dp.transpose(-1,-2)@x)
            del p,dp
        return dq,dk,dv,None

def attend(q,k,v,size=256):
    if not isinstance(size,int) or isinstance(size,bool) or size<1:raise ValueError('tile size')
    if any(x.ndim!=4 or x.numel()==0 for x in (q,k,v)):raise ValueError('expected [B,H,T,D]')
    if (v.shape[:3]!=k.shape[:3] or q.shape[0]!=k.shape[0] or q.shape[2:]!=k.shape[2:]
        or q.size(1)%k.size(1)):raise ValueError('incompatible query and KV heads')
    if (q.dtype not in (torch.float32,torch.float64) or
        any(x.dtype!=q.dtype or x.device!=q.device for x in (k,v))):raise TypeError('FP32 or FP64 tensors on one device')
    if torch.is_autocast_enabled(q.device.type):raise ValueError('disable autocast for FP32 attention')
    return _CausalGQA.apply(q,k,v,min(size,q.size(2)))

def full_att(y,w,valid,aux=False,*,size=256):
    """Full attention path without detached teacher distillation, up to 2048 tokens."""
    if __package__:
        from . import blocks
    else:
        import blocks
    from torch.nn.functional import linear
    if aux or y.size(1)>2048:raise ValueError('requires the reference teacher/indexer path')
    def proj(n,d=256):
        return linear(y,w[n+'.weight']).unflatten(-1,(-1,d)).transpose(1,2)
    q,gate=proj('attn_q',512).chunk(2,-1)
    q=blocks.rotate(blocks.norm(q,w['attn_q_norm.weight']))
    k=blocks.rotate(blocks.norm(proj('attn_k'),w['attn_k_norm.weight']))
    if q.shape[1]!=8*k.shape[1]:raise ValueError('expected Qwen4 group width')
    attended=attend(q,k,proj('attn_v'),size)
    return linear((attended*gate.sigmoid()).transpose(1,2).flatten(-2),w['attn_output.weight']),None
