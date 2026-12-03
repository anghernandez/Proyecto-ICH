#!/usr/bin/env python3
"""Analyze previously collected MobileNetV2 CPU measurements; no new inference."""
import argparse
import csv
import re
from pathlib import Path
from collections import defaultdict
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--profile', type=Path, default=Path('results/cpu_profile_kria'))
parser.add_argument('--roofline', type=Path, default=Path('results/cpu_roofline_kria'))
parser.add_argument('--counters', type=Path, default=Path('results/cpu_counters_kria/definitive'))
parser.add_argument('--no-plots', action='store_true')
a = parser.parse_args()
out = a.roofline / 'analysis'
out.mkdir(parents=True, exist_ok=True)

def read_csv(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))

def save_csv(p, rows):
    with p.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def cost(op, d):
    # FLOP convention: +,-,*,/,sqrt each count as one; comparisons excluded.
    # Conv no bias; BN affine with bias; Linear with bias.
    # Bytes: unique useful tensor elements per invocation, FP32.
    if op == 'ReLU6':
        return 0, 8*d['size']
    if op == 'LayerAdd':
        return 2*d['size'], 12*d['size']
    b = d['batch_size']
    if op == 'Linear':
        i,o = d['in_features'],d['out_features']
        return 2*b*i*o+b*o,4*(b*i+i*o+o+b*o)
    h,w = d['input_height'],d['input_width']
    if op == 'BatchNorm2D':
        c = d['channels']
        return 4*b*c*h*w+2*b*c,4*(2*b*c*h*w+4*c)
    if op == 'GlobalAvgPool2D':
        c = d['channels']
        return b*c*(h*w+1),4*b*c*(h*w+1)
    if op == 'Pointwise Conv2D':
        i,o = d['input_channels'],d['output_channels']
        return 2*b*h*w*i*o,4*(b*h*w*(i+o)+i*o)
    if op not in ('Conv2D','Depthwise Conv2D'):
        raise ValueError(op)
    oh,ow,kh,kw,sh,sw,ph,pw = [d[k] for k in (
        'output_height','output_width','kernel_height','kernel_width',
        'stride_height','stride_width','padding_height','padding_width')]
    vh = sum(0 <= r*sh+k-ph < h for r in range(oh) for k in range(kh))
    vw = sum(0 <= r*sw+k-pw < w for r in range(ow) for k in range(kw))
    if op == 'Conv2D':
        i,o = d['input_channels'],d['output_channels']
        groups = i*o
    else:
        i = o = d['channels']
        groups = i
    return 2*b*groups*vh*vw,4*(b*i*h*w+b*o*oh*ow+groups*kh*kw)

signature = {}
per_call = []
per_op = []
for n in range(1,5):
    samples = defaultdict(list)
    for r in range(1,4):
        data = read_csv(a.profile / f'round_{r}' / f'threads_{n}' / 'kernels.csv')
        assert len(data) == 120*151
        seen = set()
        for row in data:
            k = int(row['call_index'])
            key = (int(row['iteration']),k)
            assert key not in seen
            seen.add(key)
            sig = (row['etapa'],row['forma_tensor'])
            assert signature.setdefault(k,sig) == sig
            samples[k].append(float(row['tiempo_ms']))
        assert seen == {(i,k) for i in range(1,121) for k in range(151)}
    assert set(samples) == set(range(151))
    groups = defaultdict(lambda: {'calls':0,'flops':0,'useful_bytes':0,'mean_ms':0.0})
    for k in sorted(samples):
        assert len(samples[k]) == 360
        op,shape = signature[k]
        d = {key:int(v) for key,v in re.findall(r'(\w+)=(\d+)',shape)}
        f,by = cost(op,d)
        t = float(np.mean(samples[k]))
        per_call.append(dict(threads=n,call_index=k,operation=op,shape=shape,
            flops=f,useful_bytes=by,mean_ms=t,intensity=f/by,gflops=f/t/1e6))
        g = groups[op]
        g['calls'] += 1
        g['flops'] += f
        g['useful_bytes'] += by
        g['mean_ms'] += t
    for op,g in groups.items():
        per_op.append(dict(threads=n,operation=op,**g,
            intensity=g['flops']/g['useful_bytes'],gflops=g['flops']/g['mean_ms']/1e6))
    assert sum(g['flops'] for g in groups.values()) == 626596936
    assert sum(g['useful_bytes'] for g in groups.values()) == 173065024
save_csv(out/'per_call.csv',per_call)
save_csv(out/'per_operation.csv',per_op)

counters = {int(r['threads']):r for r in read_csv(a.counters/'summary_counters.csv')}
roofs = []
for n in range(1,5):
    fma = [float(r['value']) for r in read_csv(a.roofline/f'threads_{n}.csv') if r['test']=='FMA']
    triad = [float(row['value']) for r in range(1,4)
        for row in read_csv(a.roofline/'triad_validation'/f'round_{r}_threads_{n}.csv') if row['test']=='Triad']
    assert len(fma)==10 and len(triad)==30
    p,bw = float(np.mean(fma)),float(np.mean(triad))
    c = counters[n]
    roofs.append(dict(
        threads=n,
        peak_gflops=p,
        triad_gbs=bw,
        ridge=p/bw,
        global_intensity_analytical=626596936/173065024,
        global_gflops=float(c['estimated_gflops'])
    ))
save_csv(out/'roofs.csv',roofs)

print('FLOP/inferencia: 626596936 (calculo analitico)')
print('Bytes utiles/inferencia: 173065024; intensidad analitica: 3.620587')
print('CSV guardados en',out)
if not a.no_plots:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('Matplotlib no instalado; CSV completos. Instalar para generar figuras.')
        raise SystemExit(0)
    x = np.logspace(-2,3,500)
    fig,ax = plt.subplots(figsize=(8,5))
    for r in roofs:
        n=r['threads']; p=r['peak_gflops']; bw=r['triad_gbs']
        line,=ax.loglog(x,np.minimum(p,bw*x),label=f'{n} nucleos')
        ax.scatter(r['global_intensity_analytical'],r['global_gflops'],color=line.get_color(),marker='o')
    ax.set(xlabel='Intensidad analitica (FLOP/byte util)',ylabel='Rendimiento (GFLOP/s)',title='Roofline global orientativo: ARM Cortex-A53')
    ax.grid(True,which='both',alpha=.25);ax.legend();fig.tight_layout()
    fig.savefig(out/'roofline_global.pdf');plt.close(fig)
    for n in (1,4):
        r=roofs[n-1]
        fig,ax=plt.subplots(figsize=(8,5))
        ax.loglog(x,np.minimum(r['peak_gflops'],r['triad_gbs']*x),'--',label='Techo de referencia FMA/Triad')
        for row in per_op:
            if row['threads']==n and row['flops']>0:
                ax.scatter(row['intensity'],row['gflops'],label=row['operation'])
        ax.set(xlabel='Intensidad analitica (FLOP/byte util)',ylabel='Rendimiento (GFLOP/s)',title=f'Diagrama orientativo por operacion: {n} nucleos')
        ax.grid(True,which='both',alpha=.25);ax.legend(fontsize=8);fig.tight_layout()
        fig.savefig(out/f'roofline_operations_{n}.pdf');plt.close(fig)
    print('Figuras PDF guardadas en',out)
