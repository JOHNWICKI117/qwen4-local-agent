"""CPU checks against recurrent and dense DeltaNet reference implementations."""
import math
from pathlib import Path
import sys
import unittest

import torch
from torch.nn.functional import normalize
if __package__:
    from . import blocks
    from .chunk_gdn import solve
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import blocks
    from chunk_gdn import solve


def inputs(t=17, dtype=torch.float64):
    rng=torch.Generator(device='cpu').manual_seed(3244+t)
    def rand(*shape):
        return torch.randn(*shape, generator=rng, device='cpu', dtype=torch.float64)
    q,k=tuple(normalize(rand(2,t,3,7),dim=-1).transpose(1,2) for _ in range(2))
    v=rand(2,t,3,5).transpose(1,2)
    logd=-rand(2,t,3).abs().transpose(1,2)
    beta=rand(2,t,3).sigmoid().transpose(1,2)
    state=rand(2,3,7,5)
    return tuple(x.to(dtype).requires_grad_() for x in (q,k,v,logd,beta,state))


def recurrent(q,k,v,logd,beta,state):
    ys=[]
    for i in range(q.shape[2]):
        p=state*logd[:,:,i,None,None].exp()
        key=k[:,:,i:i+1,:]
        u=(v[:,:,i:i+1,:]-key@p)*beta[:,:,i,None,None]
        state=p+key.transpose(-1,-2)@u
        ys.append(q[:,:,i:i+1,:]@state / math.sqrt(q.shape[-1]))
    return torch.cat(ys,dim=2),state


def loss(out):
    y,s=out
    return y.sin().sum()+s.square().sum()*0.2


class ChunkGDN(unittest.TestCase):
    def test_recurrence_and_gradients(self):
        for dtype,tol in ((torch.float64,2e-12),(torch.float32,1.5e-5)):
            args=inputs(dtype=dtype)
            ref=recurrent(*args)
            grad=torch.autograd.grad(loss(ref),args)
            errors=[0.,0.,0.]
            for size,ck in [(1,False),(6,False),(6,True),(32,True)]:
                actual=solve(*args[:5],initial_state=args[-1],chunk_size=size,checkpoint=ck,return_state=True)
                dg=torch.autograd.grad(loss(actual),args)
                for j,(x,z) in enumerate(zip((*actual,*dg),(*ref,*grad))):
                    torch.testing.assert_close(x,z,atol=tol,rtol=tol)
                    errors[min(j,2)]=max(errors[min(j,2)],(x-z).detach().abs().max().item())
            print(dtype,'max abs errors: output, final state, all gradients',errors)

    def test_dense_reference_no_state(self):
        a=inputs(73)[:5]
        ref=blocks.solve(*a)
        y=solve(*a,chunk_size=16,checkpoint=True)
        torch.testing.assert_close(y,ref,rtol=1e-11,atol=1e-11)
        for x,z in zip(torch.autograd.grad(y.sum(),a),torch.autograd.grad(ref.sum(),a)):
            torch.testing.assert_close(x,z,rtol=1e-10,atol=1e-10)

    def test_prefix_isolation(self):
        a=inputs(19)
        y=solve(*a[:5],chunk_size=8,initial_state=a[5])
        mutated=[torch.cat((x[:,:,:11],torch.zeros_like(x[:,:,11:])),2) for x in a[:5]]
        z=solve(*mutated,chunk_size=8,initial_state=a[5])
        torch.testing.assert_close(y[:,:,:11],z[:,:,:11],rtol=0,atol=0)
        for g in torch.autograd.grad(y[:,:,:11].sum(),a[:5]):
            self.assertEqual(g[:,:,11:].count_nonzero().item(),0)

    def test_two_calls(self):
        a=inputs(21)
        opt=dict(chunk_size=5,return_state=True,checkpoint=True)
        y,s=solve(*(x[:,:,:7] for x in a[:5]),initial_state=a[-1],**opt)
        tail,s=solve(*(x[:,:,7:] for x in a[:5]),initial_state=s,**opt)
        got=(torch.cat((y,tail),2),s)
        ref=recurrent(*a)
        torch.testing.assert_close(got,ref)
        torch.testing.assert_close(torch.autograd.grad(loss(got),a),torch.autograd.grad(loss(ref),a))

    def test_low_precision_and_autocast(self):
        for dtype,tol in ((torch.float16,0.002),(torch.bfloat16,0.02)):
            a=inputs(65,dtype)
            ref=recurrent(*(x.detach().float() for x in a))
            with torch.autocast('cpu',dtype=torch.bfloat16):
                pair=solve(*a[:5],initial_state=a[-1],return_state=True,chunk_size=12,checkpoint=True)
            for x,z in zip(pair,ref):
                self.assertEqual(x.dtype,dtype)
                torch.testing.assert_close(x.float(),z,rtol=tol,atol=tol)
            for g in torch.autograd.grad(loss(pair),a):self.assertTrue(g.isfinite().all())

    def test_extreme_decay(self):
        a=list(inputs(129,torch.float32))
        a[3]=torch.full_like(a[3],-500.,requires_grad=True)
        y,s=solve(*a[:5],initial_state=a[-1],return_state=True)
        torch.testing.assert_close((y,s),recurrent(*a))
        for g in torch.autograd.grad(loss((y,s)),a):self.assertTrue(g.isfinite().all())

    def test_empty_and_bad_chunk(self):
        a=inputs(0)
        y,s=solve(*a[:5],initial_state=a[-1],return_state=True)
        self.assertEqual(y.shape,a[2].shape)
        torch.testing.assert_close(s,a[-1])
        with self.assertRaises(ValueError):solve(*a[:5],chunk_size=0)

if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
