"""Vectorized CPU reference image. Requires numpy and Pillow; no Qt or GPU."""
import argparse
import json
import math
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image
from tools.zeta_reference_math import COEFFICIENTS, FIXED_POINT, LANCZOS

LN2=np.log(2.0)


def eta(s, derivatives=False):
    result=np.zeros(s.shape,dtype=np.complex128)
    d2=np.zeros(s.shape,dtype=np.complex128) if derivatives else None
    d3=np.zeros(s.shape,dtype=np.complex128) if derivatives else None
    for j,w in enumerate(COEFFICIENTS):
        t=np.log(j+1.0); term=(-1 if j%2 else 1)*w*np.exp(-s*t)
        result+=term*(-t if derivatives else 1)
        if derivatives:
            d2+=term*t*t; d3-=term*t*t*t
    return (result,d2,d3) if derivatives else result


def zeta(q):
    """Vector CPU reference; NaN means not reliably evaluated."""
    q=np.asarray(q,dtype=np.complex128)
    out=np.full(q.shape,complex(np.nan,np.nan),dtype=np.complex128)
    finite=np.isfinite(q.real)&np.isfinite(q.imag)
    high=finite&(q.real>30);out[high]=1
    active=finite&~high&(np.abs(q-1)>=1e-7)&(np.abs(q.imag)<=45)
    if not active.any(): return out
    z=q[active]; reflect=(z.real<.5)&(np.abs(z)>=.05)
    x=np.where(reflect,1-z,z)
    k=np.rint(x.imag*LN2/(2*np.pi)); root=1+1j*k*2*np.pi/LN2; d=x-root
    near=(np.abs(d)<1e-4)&(k!=0)
    value=np.empty(x.shape,dtype=np.complex128)
    ordinary=~near
    with np.errstate(all='ignore'):
        value[ordinary]=eta(x[ordinary])/(1-np.exp((1-x[ordinary])*LN2))
        if near.any():
            a,b,c=eta(root[near],True);dn=d[near]
            value[near]=(a+b*dn/2+c*dn*dn/6)/(LN2-LN2**2*dn/2+LN2**3*dn*dn/6)
        if reflect.any():
            s=z[reflect];g=1-s;v=g-1
            a=np.full(v.shape,LANCZOS[0],dtype=np.complex128)
            for i,c in enumerate(LANCZOS[1:],1): a+=c/(v+i)
            t=v+7.5; loggamma=.5*np.log(2*np.pi)+(v+.5)*np.log(t)-t+np.log(a)
            w=np.pi*s/2; positive=w.imag>=0
            logsine=np.empty(w.shape,dtype=np.complex128)
            wp=w[positive];wn=w[~positive]
            logsine[positive]=wp.imag-np.log(2)+1j*(np.pi/2-wp.real)+np.log(1-np.exp(-2*wp.imag+2j*wp.real))
            logsine[~positive]=-wn.imag-np.log(2)+1j*(wn.real-np.pi/2)+np.log(1-np.exp(2*wn.imag-2j*wn.real))
            value[reflect]*=np.exp(s*LN2+(s-1)*np.log(np.pi)+logsine+loggamma)
    out[active]=value
    return out


def render(width,height,iterations,samples):
    x0,y0,scale=3.5,19.0,7.0
    counts=np.zeros((height,width,3),np.float64); failures=0
    palette=np.array([[.025,.035,.20],[.30,.07,.50],[.72,.21,.55],[1.,.69,.50],[.015,.012,.045]])
    for sample in range(samples):
        # deterministic stratified offsets, in pixel units
        jx=((sample*.754877666)%1)-.5 if samples>1 else 0
        jy=((sample*.569840296)%1)-.5 if samples>1 else 0
        x=x0+((np.arange(width)+.5+jx)*2/height-width/height)*scale
        y=y0+(1-(np.arange(height)+.5+jy)*2/height)*scale
        orbit=x[None,:]+1j*y[:,None];active=np.ones((height,width),bool)
        steps=np.zeros((height,width),np.int32);valid=np.ones((height,width),bool)
        for i in range(iterations+1):
            done=active&(np.abs(orbit-FIXED_POINT)<.01)
            steps[done]=i;active[done]=False
            if i==iterations or not active.any(): break
            vals=zeta(orbit[active]);good=np.isfinite(vals.real)&np.isfinite(vals.imag)
            ix=np.flatnonzero(active); bad=ix[~good];valid.flat[bad]=False;active.flat[bad]=False
            orbit.flat[ix[good]]=vals[good]
        converged=valid&~active
        # Same palette interpolation as shader (sRGB stops, linear interpolation).
        v=np.clip(steps/40.0,0,1)*4; idx=np.minimum(v.astype(int),3); frac=v-idx
        stops=np.where(palette<=.04045,palette/12.92,((palette+.055)/1.055)**2.4)
        colors=stops[idx]*(1-frac[...,None])+stops[idx+1]*frac[...,None]
        colors[~converged]=0;colors[~valid]=[0,1,0]
        counts+=colors;failures+=np.count_nonzero(~valid)
    linear=counts/samples;srgb=np.where(linear<=.0031308,12.92*linear,1.055*np.maximum(linear,0)**(1/2.4)-.055)
    return np.uint8(np.clip(srgb*255+0.5,0,255)), failures/(width*height*samples)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='zeta_cpu_reference.png');ap.add_argument('--width',type=int,default=480);ap.add_argument('--height',type=int,default=270);ap.add_argument('--iterations',type=int,default=80);ap.add_argument('--samples',type=int,default=1)
    args=ap.parse_args();image,failed=render(args.width,args.height,args.iterations,args.samples);Image.fromarray(image).save(args.output)
    print(json.dumps({'output':args.output,'size':[args.width,args.height],'iterations':args.iterations,'samples':args.samples,'unsupported_fraction':failed},ensure_ascii=False))
if __name__=='__main__': main()
