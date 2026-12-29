"""Ragged expert linear operator. No expert-weight expansion, no padding to the busiest expert."""
import torch
import torch.nn.functional as F
class Segments(torch.autograd.Function):
    capture=None
    @staticmethod
    def forward(ctx,values,weights,sizes):
        assert values.size(0)==sum(sizes) and len(sizes)==weights.size(0)
        ctx.save_for_backward(values,weights)
        ctx.sizes=sizes
        result=values.new_empty((values.size(0),weights.size(1)))
        pos=0
        for j,n in enumerate(sizes):
            if n:
                torch.mm(values[pos:pos+n],weights[j].t(),out=result[pos:pos+n])
                pos+=n
        return result
    @staticmethod
    def backward(ctx,dy):
        x,w=ctx.saved_tensors
        dx=torch.empty_like(x)
        dw=torch.empty_like(w) if ctx.needs_input_grad[1] else None
        pos=0
        for j,n in enumerate(ctx.sizes):
            if n:
                d=dy[pos:pos+n]
                torch.mm(d,w[j],out=dx[pos:pos+n])
                if dw is not None:torch.mm(d.t(),x[pos:pos+n],out=dw[j])
                pos+=n
            elif dw is not None:
                dw[j].zero_()
        if dw is not None and Segments.capture is not None:
            Segments.capture[w.data_ptr()]=(x.detach(),dy.detach(),ctx.sizes)
        return dx,dw,None

def experts(y,w,routes,router=None):
    x=y.flatten(0,1)
    logits=F.linear(x,w['ffn_gate_inp.weight'])
    if router is not None:logits=router(logits)
    top,idx=logits.topk(8,-1)
    routes.append(idx.detach())
    prob=top.softmax(-1)
    ids=idx.flatten()
    order=ids.argsort(stable=True)
    counts=ids.bincount(minlength=256).tolist()
    t=x[order//8]
    def mm(a,n):
        return Segments.apply(a,w['ffn_'+n+'_exps.weight'],counts)
    z=mm(F.silu(mm(t,'gate'))*mm(t,'up'),'down')
    z=(z[order.argsort()].view(x.size(0),8,-1)*prob.unsqueeze(-1)).sum(1)
    def ml(a,n):return F.linear(a,w['ffn_'+n+'_shexp.weight'])
    sh=ml(F.silu(ml(x,'gate'))*ml(x,'up'),'down')
    return (z+sh*(x@w['ffn_gate_inp_shexp.weight']).sigmoid().unsqueeze(-1)).view_as(y)
