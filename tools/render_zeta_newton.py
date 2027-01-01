"""Diagnostic CPU float64 Newton basins of ζ; requires numpy and Pillow."""
import argparse
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image
from tools.render_zeta_reference import zeta

ROOTS=np.array([14.1347251417347,21.0220396387716,25.0108575801457,
                30.4248761258595,32.9350615877392,37.5861781588257,40.9187190121475])
COLORS=np.array([[.97,.58,.58],[.81,.34,.62],[.62,.27,.80],[.93,.55,.73],
                 [.72,.42,.80],[.92,.59,.50],[.63,.34,.71]])
BACKGROUND=np.array([.035,.06,.29])


def newton_image(width,height,iterations=24):
    # square pixels, viewport centred at (3.5,19), height 14 complex units
    x=3.5+((np.arange(width)+.5)*2/height-width/height)*7
    y=19+(1-(np.arange(height)+.5)*2/height)*7
    v=x[None,:]+1j*y[:,None]; active=np.ones(v.shape,bool)
    bad=np.zeros(v.shape,bool); matched=np.full(v.shape,-1,np.int32); steps=np.zeros(v.shape,np.int32)
    for i in range(iterations):
        if not active.any():break
        indices=np.flatnonzero(active);p=v.flat[indices]
        f=zeta(p);good=np.isfinite(f.real)&np.isfinite(f.imag)
        # Do not call a numerical failure a root or a proof of divergence.
        bad.flat[indices[~good]]=True;active.flat[indices[~good]]=False
        indices=indices[good];p=p[good];f=f[good]
        done=np.abs(f)<.001
        if done.any():
            ps=p[done];r=np.argmin(np.abs(ps.imag[:,None]-ROOTS[None,:]),axis=1)
            valid=(np.abs(ps.real-.5)<.02)&(np.abs(ps.imag-ROOTS[r])<.02)
            matched.flat[indices[done][valid]]=r[valid]
            steps.flat[indices[done][valid]]=i
            active.flat[indices[done]]=False
        indices=indices[~done];p=p[~done];f=f[~done]
        if not len(p):continue
        h=.003
        fp=zeta(p+h);fm=zeta(p-h);d=(fp-fm)/(2*h)
        good=np.isfinite(d.real)&np.isfinite(d.imag)&(np.abs(d)>1e-5)
        # Small derivative, extreme step, out of the validated domain: unresolved background.
        active.flat[indices[~good]]=False
        indices=indices[good];p=p[good];f=f[good];d=d[good]
        with np.errstate(all='ignore'): p=p-f/d
        good=np.isfinite(p.real)&np.isfinite(p.imag)&(np.abs(p.real)<=30)&(np.abs(p.imag)<=40)
        active.flat[indices[~good]]=False
        v.flat[indices[good]]=p[good]
    rgb=np.broadcast_to(BACKGROUND,(height,width,3)).copy()
    hit=matched>=0
    # Darker boundaries from the iteration count, not a postprocess blur.
    brightness=.35+.65*np.exp(-steps[hit]/18.)
    rgb[hit]=COLORS[matched[hit]]*brightness[:,None]
    rgb[bad]=[0,1,0]
    return np.uint8(np.clip(rgb*255+.5,0,255)), {'invalid_fraction':float(np.mean(bad)),
             'converged_fraction':float(np.mean(hit)), 'unresolved_fraction':float(np.mean((~bad)&(~hit)))}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--width',type=int,default=480);parser.add_argument('--height',type=int,default=270);parser.add_argument('--iterations',type=int,default=24);parser.add_argument('--output',default='zeta_newton_cpu.png')
    a=parser.parse_args();image,stats=newton_image(a.width,a.height,a.iterations);Image.fromarray(image).save(a.output)
    print(json.dumps({'output':a.output,'width':a.width,'height':a.height,'iterations':a.iterations,**stats}))
if __name__=='__main__':main()
