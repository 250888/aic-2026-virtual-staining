from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .registry import RestorationOutput, register_model


class WindowAttention(nn.Module):
    def __init__(self, dim, window=8, shift=0):
        super().__init__()
        self.window=window; self.shift=shift
        self.qkv=nn.Conv2d(dim, dim*3, 1)
        self.proj=nn.Conv2d(dim, dim, 1)
        self.rel=nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.scale=(dim//4)**-0.5
    def forward(self, x):
        b,c,h,w=x.shape
        if self.shift: x=torch.roll(x,(-self.shift,-self.shift),(-2,-1))
        ph=(self.window-h%self.window)%self.window
        pw=(self.window-w%self.window)%self.window
        if ph or pw: x=F.pad(x,(0,pw,0,ph),mode='reflect')
        hp,wp=x.shape[-2:]
        q,k,v=self.qkv(x).chunk(3,1)
        kh,kw=hp//self.window,wp//self.window
        def win(t):
            return t.view(b,c,kh,self.window,kw,self.window).permute(0,2,4,1,3,5).reshape(b,kh*kw,c,self.window*self.window)
        q,k,v=win(q),win(k),win(v)
        attn=(q.transpose(-2,-1)@k)*self.scale
        attn=attn.softmax(-1)
        out=<EMAIL>(-2,-1)
        out=out.view(b,kh,kw,c,self.window,self.window).permute(0,3,1,4,2,5).reshape(b,c,hp,wp)
        out=self.proj(out)+self.rel(x)
        if ph or pw: out=out[...,:h,:w]
        if self.shift: out=torch.roll(out,(self.shift,self.shift),(-2,-1))
        return out

class Block(nn.Module):
    def __init__(self, dim, window=8, shift=0):
        super().__init__()
        self.norm1=nn.GroupNorm(8,dim)
        self.attn=WindowAttention(dim,window,shift)
        self.norm2=nn.GroupNorm(8,dim)
        self.ffn=nn.Sequential(nn.Conv2d(dim,dim*2,1),nn.GELU(),nn.Conv2d(dim*2,dim,1))
    def forward(self,x):
        x=x+self.attn(self.norm1(x))
        return x+self.ffn(self.norm2(x))

class Down(nn.Module):
    def __init__(self,ci,co):
        super().__init__()
        self.op=nn.Conv2d(ci,co,3,stride=2,padding=1)
        self.blocks=nn.Sequential(Block(co,8,0),Block(co,8,4))
    def forward(self,x): return self.blocks(self.op(x))

class Up(nn.Module):
    def __init__(self,ci,sk,co):
        super().__init__()
        self.conv=nn.Conv2d(ci+sk,co,3,padding=1)
        self.blocks=nn.Sequential(Block(co,8,0),Block(co,8,4))
    def forward(self,x,sk):
        x=F.interpolate(x,size=sk.shape[-2:],mode='bilinear',align_corners=False)
        return self.blocks(self.conv(torch.cat([x,sk],1)))

class UformerB(nn.Module):
    def __init__(self, targets, input_channels=1, target_channels=None, base_channels=64, deep_supervision=True, output_activation='sigmoid', **_):
        super().__init__()
        self.targets=list(targets); self.deep_supervision=bool(deep_supervision); self.output_activation=output_activation
        ch=int(base_channels)
        self.stem=nn.Conv2d(input_channels,ch,3,padding=1)
        self.d1=Down(ch,ch*2); self.d2=Down(ch*2,ch*4); self.d3=Down(ch*4,ch*8)
        self.mid=nn.Sequential(Block(ch*8,8,0),Block(ch*8,8,4))
        self.u3=Up(ch*8,ch*4,ch*4); self.u2=Up(ch*4,ch*2,ch*2); self.u1=Up(ch*2,ch,ch)
        self.heads=nn.ModuleDict(); self.aux=nn.ModuleDict()
        for t in self.targets:
            self.heads[t]=nn.Conv2d(ch,1,3,padding=1)
            self.aux[t]=nn.Conv2d(ch*4,1,3,padding=1)
    def forward(self, image, targets=None):
        s1=self.stem(image); s2=self.d1(s1); s3=self.d2(s2); s4=self.d3(s3)
        b=self.mid(s4); u3=self.u3(b,s3); u2=self.u2(u3,s2); u1=self.u1(u2,s1)
        preds={}; ds={}
        for t in self.targets:
            p=self.heads[t](u1)
            if self.output_activation=='sigmoid': p=torch.sigmoid(p)
            preds[t]=p
            if self.deep_supervision:
                a=F.interpolate(self.aux[t](u3),size=p.shape[-2:],mode='bilinear',align_corners=False)
                if self.output_activation=='sigmoid': a=torch.sigmoid(a)
                ds[t]={int(a.shape[-1]): a}
        return RestorationOutput(predictions=preds, deep_supervision=ds)


def _build_uformer_b(*args, **kwargs):
    return UformerB(*args, **kwargs)

register_model("uformer_b", "UformerB", "uformer")(_build_uformer_b)
