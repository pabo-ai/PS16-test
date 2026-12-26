"""Snares, hats and electric-piano chords made from openly licensed recordings.
Usage: python3 make_real.py RAWDIR OUTDIR   (RAWDIR: mono 44.1 kHz wavs)
Sources
  vc_*     Versilian Community Sample Library, Legacy Snares       CC0
  hh_vc_*  the same library, Hi-Hat Cymbal: HitC v3, HitO          CC0
  hh_sw_*  Karoryfer Swirly Drums: tight vl9, half vl7             CC0
  hh_rc_*  Karoryfer Big Rusty Drums: cl_brush/oh vl5              CC0
  vs_*  VS Chamber Orchestra: Community Edition, flute, celli,
           violas, tenor trombone, trumpet (its octave names are one low) CC0
  rh_*  jRhodes3d by Jeffrey Learman (1977 Rhodes Mark I)          CC BY 4.0"""
import sys, os
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly, resample
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_boom2 import SR, T, bp, peak, tape, pad, wet, finish
RAW, OUT = sys.argv[1:3]; rng = np.random.default_rng(7)

def load(n):
    x = wavfile.read(f'{RAW}/{n}.wav')[1].astype(float); a = np.abs(x)
    o = max(0, int(np.argmax(a > .02*a.max()))-30); return x[o:]
unit = lambda x: x/np.abs(x).max()
def speed(x, semis):
    r = 2**(semis/12); return np.interp(np.arange(0, len(x)-1, r), np.arange(len(x)), x)
def sampler(x, sr=26040, bits=12, lo=11000):
    """Old sampler: 26 kHz, 12 bits, and the soft filter at its output."""
    n = int(len(x)*sr/SR); y = resample(bp(x, hi=12500, order=2), n)
    q = 2**(bits-1); y = np.round(unit(y)*.95*q)/q
    i = np.minimum((np.arange(len(x))*sr/SR).astype(int), n-1)      # held steps: its grit
    return bp(y[i], hi=lo, order=2)
def squash(x, amt, ms=45):
    """Parallel compression: lifts the body and tail, leaves the crack alone."""
    e = np.abs(x); k = np.exp(-1/(ms/1000*SR)); g = np.empty_like(e); s = 0
    for i, v in enumerate(e): s = max(v, s*k); g[i] = s
    c = x*np.minimum(1/np.maximum(g, .02), 14); return x+amt*c*np.clip(np.arange(len(x))/(.004*SR), 0, 1)
def gate(x, hold, rel):
    t = np.arange(len(x))/SR; return x*np.where(t < hold, 1, np.exp(-(t-hold)/rel))

def snare(hard=True):                # dry and tight, 45 rpm feel; the soft hit is a real soft hit
    x = squash(unit(speed(pad(load('vc_snare_ff1' if hard else 'vc_snare_f1'), .6), 0)), .1)
    x = peak(peak(x, 230, 1, 1.2), 2600, 2.5, .8); y = unit(tape(unit(x), .8))
    y = unit(y+.3*sampler(y))            # a little of the old sampler, not all of it
    return finish(gate(y, .08, .05), .35, 110, 11000 if hard else 8500, .08, hot=1 if hard else 0)
def hat(name, semis, hold, rel, lo, hi, soften, dur):
    """soften: ms over which the stick attack fades in, so it ticks instead of clicking."""
    x = unit(speed(pad(load(name), 1.2), semis)); t = np.arange(len(x))/SR
    x = x*(1-np.exp(-t/(soften/1000))) if soften else x
    x = bp(unit(x), lo, order=3); x = peak(x, 3600, -3, 1); return finish(gate(x, hold, rel), dur, lo, hi, min(.08, dur/3))
HATS = {'hat-a': ('hh_sw_tight', 0, .012, .022, 1500, 10500, .25, .14),      # tight, tiny tick
        'hat-b': ('hh_vc_closed', -1, .015, .026, 900, 7500, .35, .16),       # darker, as from a record
        'hat-c': ('hh_rc_brush', 0, .02, .03, 1200, 9500, 0, .18),            # brushed, softest
        'open-a': ('hh_sw_half', 0, .09, .065, 1200, 9000, .5, .45),          # barely open, short
        'open-b': ('hh_vc_open', -1, .16, .17, 800, 7000, .6, .8)}            # darker, longer

RH = {40: 'rh_040', 45: 'rh_045', 50: 'rh_050', 55: 'rh_055', 59: 'rh_059', 62: 'rh_062', 65: 'rh_065', 71: 'rh_071'}
def note(m, v, dur):
    k = min(RH, key=lambda q: abs(q-m)); n = int(6*SR)
    a, b = (pad(load(f'{RH[k]}_{q}'), 6)[:n] for q in (4, 2)); lv = lambda y: y/np.sqrt((y[2000:40000]**2).mean())
    x = pad(speed(lv(a) if v < .6 else lv(b), m-k), dur)             # played softer or harder, never mixed
    return v*x/np.sqrt((x[2000:40000]**2).mean())
CH = {'Cm9': [(48, .8), (58, .5), (62, .55), (63, .45), (67, .75)], 'Fm9': [(41, .8), (56, .5), (60, .55), (63, .45), (67, .75)],
      'Abmaj9': [(44, .8), (55, .5), (58, .55), (60, .45), (63, .75)], 'G7b9': [(43, .8), (53, .5), (59, .55), (62, .45), (68, .75)]}
def chord(name, hard=False, dur=3.4, tr=0):
    x = np.zeros(int(dur*SR)); at = 0
    for m, v in CH[name]:
        s = note(m+tr, v if not hard else max(v, .61), dur); j = int(at*SR)
        x[j:] += (v/max(v, .61) if hard else 1)*s[:len(x)-j]; at += rng.uniform(.004, .012)
    return unit(x)
def wow(x, d=.0004):
    t = np.arange(len(x))/SR; return np.interp(t+d*np.sin(2*np.pi*.55*t+1)+d*.12*np.sin(2*np.pi*5.5*t), t, x)
def keys(c):                         # as if chopped from a record: played high, slowed down, clean
    x = speed(pad(chord(c, True, 3.0, 3), 3.0), -3); x = squash(x, .1, 160)
    x = wow(tape(unit(x), .6, .05)); x = bp(peak(peak(x, 180, 1.5, .8), 1300, 1.5, .8), hi=5200)
    h = rng.standard_normal(len(x)); cr = np.zeros(len(x)); i = rng.integers(0, len(x), 34); cr[i] = rng.normal(0, 1, 34)*rng.random(34)
    x = unit(x)+.0025*bp(h, 300, 6000)+.10*bp(cr, 900, 6000)
    return finish(x, 3.4, 60, 7000, .5)

def flute(dur=2.6):                  # one breath with vibrato (sounds C5), as if lifted from a record
    x = squash(unit(speed(pad(load('vs_flute'), dur+.4), 0)), .05, 160); x = bp(x, 260, order=2)
    x = wow(tape(unit(x), .7, .05)); x = wet(peak(peak(x, 700, 1.5, .8), 3200, -2, .8), .12)
    return finish(gate(x, 1.7, .45), dur, 220, 6000, .4)

def tuned(name, m, to, dur): return unit(speed(pad(load(f'{name}_{m:03d}'), dur+.5), to-m))[:int(dur*SR)]
def strings(dur=1.1):                # low, dark C minor stab: celli and violas, short bow
    x = np.zeros(int(dur*SR))
    for n, m, to, v in (('vs_cello', 36, 36, 1), ('vs_cello', 43, 43, .8), ('vs_viola', 48, 48, .7), ('vs_viola', 50, 51, .75), ('vs_viola', 55, 55, .6), ('vs_cellosp', 36, 36, .6), ('vs_violasp', 48, 48, .5)):
        y = tuned(n, m, to, dur); x[:len(y)] += v*y
    x = squash(unit(x), .25, 120); x = wow(tape(unit(x), 1.6, .1), .0003); x = unit(x)+.2*sampler(unit(x), lo=5000)
    x = peak(peak(x, 260, 2, .9), 2600, -2, .8); return finish(wet(gate(x, .3, .16), .12), dur, 55, 4800, .15)
def horns(dur=.9):                   # C minor hit: two trombones, two trumpets, sampled hot
    x = np.zeros(int(dur*SR))
    for n, m, to, v in (('vs_tbn', 46, 48, 1), ('vs_tbn', 53, 55, .9), ('vs_tpt', 63, 60, .65), ('vs_tpt', 63, 63, .6), ('vs_tpt', 65, 67, .5)):
        y = tuned(n, m, to, dur); x[:len(y)] += v*y
    x = squash(unit(x), .3, 90); x = tape(unit(x), 2.4, .14); x = unit(x)+.4*sampler(unit(x), lo=8000)
    x = peak(peak(x, 420, 2, .9), 1900, 1.5, .9); return finish(wet(gate(x, .26, .12), .1), dur, 95, 7000, .12, hot=1.5)

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    made = {'snare': snare(), 'snare-soft': snare(False), **{k: hat(*v) for k, v in HATS.items()}, 'flute': flute(), 'strings': strings(), 'horns': horns()}
    for c in CH: made[f'keys-{c.lower()}'] = keys(c)
    for k, x in made.items(): wavfile.write(f'{OUT}/{k}.wav', SR, np.round(x*32767).astype(np.int16))
