"""Text-only, short training windows in GGUF layout, float32 math.
Reference architecture: huggingface/transformers qwen4_exp, sha abe304d31ac148a72e96e64af6251df5dead416e (blob).
GDN uses a causal triangular solve. The input layout follows local GGUF tensors.
"""
import torch, math
import torch.nn.functional as F

def norm(x,w,group=None):
    grouped=x.view(*x.shape[:-1],-1,group or x.shape[-1])
    return (grouped*torch.rsqrt(grouped.square().mean(-1,keepdim=True)+1e-6)).view_as(x)*w

def hc(x,w,p):
    n=norm(x,w[p+'norm.weight'],2048)
    z=F.linear(F.silu(F.linear(n,w[p+'down.weight'])*.25),w[p+'up.weight'])
    y=(n*z.sigmoid()).unflatten(-1,(4,2048)).mean(-2)
    if p=='output_hc_':return y
    g=2*(F.linear(n,w[p+'inject.weight'])*.25).sigmoid()
    return y,g.unsqueeze(-1)

def conv(x,w,d=1):
    return F.silu(sum(F.pad(x,(0,0,j*d,0))[:,:x.size(1)]*w[:,3-j] for j in range(4)))

def ple(x,w,tab):
    k=norm(F.linear(tab,w['ple_key.weight']),w['ple_norm_key.weight'],2048)
    u=norm(x,w['ple_norm_query.weight'],2048)
    dots=(k*u).unflatten(-1,(4,2048)).sum(-1)/math.sqrt(2048)
    gates=(dots.sign()*dots.abs().clamp_min(1e-6).sqrt()).sigmoid()
    z=(F.linear(tab,w['ple_value.weight']).unsqueeze(-2)*gates.unsqueeze(-1)).flatten(-2)
    return x+z+conv(norm(z,w['ple_norm_conv.weight'],2048),w['ple_conv1d.weight'],3)

def solve(q,k,v,logd,beta):
    # beta_i * (v_i - sum_{j<i} decay(i,j) dot(k_i,k_j) u_j) = u_i
    s=logd.cumsum(-1)
    d=(s.unsqueeze(-1)-s.unsqueeze(-2)).clamp_max(0).exp().tril()
    kt=k.transpose(-2,-1)
    l=((k@kt)*d*beta[...,None]).tril(-1)
    u=torch.linalg.solve_triangular(l,v*beta[...,None],upper=False,unitriangular=True)
    return ((q@kt)*d)@u/math.sqrt(q.size(-1))

def linear_att(y,w,solver=None):
    def lin(n):return F.linear(y,w[n+'.weight'])
    q,k,v=conv(lin('attn_qkv'),w['ssm_conv1d.weight']).split([2048,2048,4096],-1)
    def heads(t):return t.unflatten(-1,(-1,128)).transpose(1,2)
    def tiled(t):
        t=heads(t)
        return (t*torch.rsqrt(t.square().sum(-1,keepdim=True)+1e-6)).repeat(1,2,1,1)
    decay=w['ssm_a']*F.softplus(lin('ssm_alpha')+w['ssm_dt.bias'])
    beta=lin('ssm_beta').sigmoid()
    z=(solver or solve)(tiled(q),tiled(k),heads(v),decay.transpose(1,2),beta.transpose(1,2))
    out=norm(z.transpose(1,2).contiguous(),w['ssm_norm.weight']).flatten(-2)
    return F.linear(out*lin('attn_gate').sigmoid(),w['ssm_out.weight'])

def rotate(x,step=1):
    freqs=torch.arange(0,64,2,device=x.device)/64
    angle=(torch.arange(x.size(-2),device=x.device)[:,None]*step)*(1e7**-freqs)
    a,b=x[...,:64].chunk(2,-1)
    return torch.cat([a*angle.cos()-b*angle.sin(),b*angle.cos()+a*angle.sin(),x[...,64:]],-1)

def full_att(y,w,valid,aux):
    def proj(n,d=256):
        return F.linear(y,w[n+'.weight']).unflatten(-1,(-1,d)).transpose(1,2)
    q,gate=proj('attn_q',512).chunk(2,-1)
    q=rotate(norm(q,w['attn_q_norm.weight']))
    k=rotate(norm(proj('attn_k'),w['attn_k_norm.weight'])).repeat_interleave(8,1)
    v=proj('attn_v').repeat_interleave(8,1)
    t=y.size(1)
    assert t<=2048
    pos=torch.arange(t,device=y.device)
    p=((q@k.transpose(-1,-2))/16).masked_fill(pos[:,None]<pos,-torch.inf).softmax(-1)
    result=F.linear(((p@v)*gate.sigmoid()).transpose(1,2).flatten(-2),w['attn_output.weight'])
    # For short sequences the hard top-k mask covers every key. Supply separate
    # teacher supervision from detached attention to the compression indexer.
    if aux:
        m=t//4
        iq=rotate(norm(proj('indexer.q_proj',128),w['indexer.q_norm.weight']))
        ik=proj('indexer.k_proj',128)[:,:,:4*m].reshape(y.size(0),1,m,4,128).mean(-2)
        ik=rotate(norm(ik,w['indexer.k_norm.weight']),4)
        score=(iq@ik.transpose(-1,-2)).relu().sum(1)/math.sqrt(128)
        mask=(pos[:m]*4+3<=pos[:,None])
        teacher=p.detach().mean(1)[:,:,:4*m].unflatten(-1,(m,4)).sum(-1)*mask
        teacher=teacher/teacher.sum(-1,keepdim=True).clamp_min(1e-10)
        logp=score.masked_fill(~mask,-1e9).log_softmax(-1)
        loss=-(teacher*logp).sum(-1)[valid].mean()
    else:loss=None
    return result,loss

def experts(y,w,routes):
    x=y.flatten(0,1)
    top,idx=F.linear(x,w['ffn_gate_inp.weight']).topk(8,-1)
    prob=top.softmax(-1)
    routes.append(idx.detach())
    # Sort once and pack the ragged segments, avoiding per-token weight copies.
    ids=idx.flatten()
    order=ids.argsort(stable=True)
    cnt=ids.bincount(minlength=256)
    width=int(cnt.max())
    dest=ids[order]*width+torch.arange(ids.numel(),device=x.device)-(cnt.cumsum(0)-cnt)[ids[order]]
    r=x.new_zeros(256*width,x.size(-1))
    r[dest]=x[order//8]
    r=r.unflatten(0,(256,width))
    def mm(a,n):return torch.bmm(a,w['ffn_'+n+'_exps.weight'].transpose(1,2))
    z=mm(F.silu(mm(r,'gate'))*mm(r,'up'),'down').flatten(0,1)
    a=z[dest][order.argsort()].view(x.size(0),8,-1)
    out=(a*prob.unsqueeze(-1)).sum(1)
    def ml(a,n):return F.linear(a,w['ffn_'+n+'_shexp.weight'])
    sh=ml(F.silu(ml(x,'gate'))*ml(x,'up'),'down')
    return (out+sh*(x@w['ffn_gate_inp_shexp.weight']).sigmoid().unsqueeze(-1)).view_as(y)

def block(i,x,w,valid,routes,tab=None,aux=False):
    if i==1:x=ple(x,w,tab)
    a,g=hc(x,w,'hc_attn_')
    if i%4==3:z,loss=full_att(a,w,valid,aux)
    else:z,loss=linear_att(a,w),None
    x=x+(g*z.unsqueeze(-2)).flatten(-2)
    a,g=hc(x,w,'hc_ffn_')
    return x+(g*experts(a,w,routes).unsqueeze(-2)).flatten(-2),loss
