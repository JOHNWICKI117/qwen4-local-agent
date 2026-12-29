"""CPU checks for tiled grouped-query attention and its first derivatives."""
import math
from pathlib import Path
import sys
import unittest

import torch

if __package__:
    from . import blocks
    from .long_attention import attend, full_att
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import blocks
    from long_attention import attend, full_att

def reference(q,k,v):
    copies=q.shape[1]//k.shape[1]
    p=q@k.repeat_interleave(copies,dim=1).transpose(-1,-2)/math.sqrt(q.shape[-1])
    mask=torch.ones(p.shape[-2:],dtype=torch.bool).triu_(1)
    return p.masked_fill(mask,-math.inf).softmax(-1)@v.repeat_interleave(copies,dim=1)

class Tiled(unittest.TestCase):
    def test_outputs_and_vjp(self):
        torch.manual_seed(19)
        for g,r,t,size in [(1,1,1,7),(2,8,19,6),(2,3,8,4),(1,4,12,1),(3,1,9,2)]:
            def rand(h,d):return torch.randn(2,t,h,d,dtype=torch.double).transpose(1,2).requires_grad_()
            inp=rand(g*r,13),rand(g,13),rand(g,11)
            y=attend(*inp,size=size)
            ref=reference(*inp)
            torch.testing.assert_close(y,ref,rtol=1e-10,atol=1e-11)
            dy=rand(g*r,11)
            torch.testing.assert_close(torch.autograd.grad(y,inp,dy),torch.autograd.grad(ref,inp,dy),rtol=1e-10,atol=1e-11)
    def test_gradcheck(self):
        x=[torch.randn(1,h,5,3,dtype=torch.double,requires_grad=True) for h in (2,1,1)]
        self.assertTrue(torch.autograd.gradcheck(lambda *abc:attend(*abc,size=2),x,fast_mode=True))
    def test_causal(self):
        q,k,v=[torch.randn(1,h,11,8) for h in (4,2,2)]
        y=attend(q,k,v,5)
        for x in (q,k,v):x[:,:,7:]*=50
        torch.testing.assert_close(y[:,:,:7],attend(q,k,v,5)[:,:,:7],rtol=0,atol=0)
    def test_reject(self):
        a=torch.randn(2,3,2,5)
        with self.assertRaises(ValueError):attend(a,a,a,0)
        with self.assertRaises(ValueError):attend(a,a[:,:2],a[:,:2])
        with self.assertRaises(TypeError):attend(a.half(),a.half(),a.half())
    def test_layer_and_projection_gradients(self):
        torch.manual_seed(6)
        y=torch.randn(2,13,7,requires_grad=True)
        w={n+'.weight':(torch.randn(*s)*.04).requires_grad_() for n,s in [
            ('attn_q',(4096,7)),('attn_k',(256,7)),('attn_v',(256,7)),
            ('attn_q_norm',(256,)),('attn_k_norm',(256,)),('attn_output',(7,2048))]}
        old=blocks.full_att(y,w,None,False)[0]
        new=full_att(y,w,None,False,size=5)[0]
        dy=torch.randn_like(new)
        inputs=[y,*w.values()]
        torch.testing.assert_close(old,new)
        torch.testing.assert_close(torch.autograd.grad(old,inputs,dy),torch.autograd.grad(new,inputs,dy),rtol=2e-4,atol=4e-6)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
