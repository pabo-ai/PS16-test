"""Snares and electric-piano chords made from openly licensed recordings.
Usage: python3 make_real.py RAWDIR OUTDIR   (RAWDIR: mono 44.1 kHz wavs)
Sources
  rc_*  Karoryfer Big Rusty Drums, snare_14/center vl10 rr1        CC0
  sw_*  Karoryfer Swirly Drums, snare_main vl10 rr1                CC0
  vc_*  Versilian Community Sample Library, Legacy Snares          CC0
  rh_*  jRhodes3d by Jeffrey Learman (1977 Rhodes Mark I)          CC BY 4.0
  wu_*  Wurlitzer EP200 by Greg Sullivan                           CC BY 3.0"""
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
def mics(*parts):
    """Several microphones of one hit: keep their timing, flip any that cancels the body."""
    out = 0
    for n, g in parts:
        x = wavfile.read(f'{RAW}/{n}.wav')[1].astype(float)[:SR]; x = g*x/np.abs(x).max()
        if np.ndim(out) and np.dot(bp(out, 120, 500), bp(x, 120, 500)) < 0: x = -x
        out = out+x
    return out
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

def snare_a():                       # dusty crack, cut short
    x = mics(('rc_top', 1), ('rc_btm', .75), ('rc_oh', .5))
    x = squash(unit(speed(pad(x, .8), 1)), .16); x = peak(peak(peak(x, 210, 2, 1.2), 480, -4, 1), 3200, 3, .8)
    return finish(gate(sampler(tape(unit(x), 2.2)), .11, .07), .45, 90, 11000, .1, hot=5)
def snare_b():                       # low, fat, a little room
    x = mics(('sw_top', 1), ('sw_btm', .8))
    x = squash(unit(speed(pad(x, .8), -1.5)), .2); x = peak(peak(peak(x, 165, 3, 1), 420, -3, 1), 2400, 3, .9)
    return finish(gate(tape(unit(wet(unit(x), .22)), 2.8), .15, .09), .55, 70, 9500, .12, hot=5)
def snare_c():                       # dry and tight, 45 rpm feel
    x = squash(unit(speed(pad(load('vc_snare_ff1'), .6), 0)), .14); x = peak(peak(x, 230, 1.5, 1.2), 2600, 4, .8)
    return finish(gate(sampler(tape(unit(x), 2)), .08, .05), .35, 110, 12000, .08, hot=5)
def snare_d():                       # loud, open, bright: two drums as one
    a = unit(speed(pad(load('vc_snare1_fff_rr1'), .8), -2)); b = unit(speed(pad(load('rc_top'), .8), -1))
    n = min(len(a), len(b)); a, b = a[:n], b[:n]
    lag = max(range(-60, 61), key=lambda k: np.dot(a[100:2500], b[100+k:2500+k]))
    x = squash(unit(a+.6*np.roll(b, -lag)), .1); x = peak(peak(x, 190, 3, 1), 520, -3, 1)
    return finish(gate(sampler(tape(unit(wet(unit(x), .12)), 2.4)), .16, .1), .6, 80, 11000, .12, hot=5)

RH = {40: 'rh_040', 45: 'rh_045', 50: 'rh_050', 55: 'rh_055', 59: 'rh_059', 62: 'rh_062', 65: 'rh_065', 71: 'rh_071'}
WU = {36: 'wu_c2f', 41: 'wu_f2f', 47: 'wu_b2f', 52: 'wu_e3f', 56: 'wu_ab3f', 61: 'wu_db4f', 68: 'wu_ab4f', 73: 'wu_db5f'}
WT = {36: 7, 41: 6, 47: 8, 52: 4, 56: 11, 61: 2, 68: 0, 73: -3}        # cents sharp, from its own map
def note(m, v, kind, dur):
    M = WU if kind == 'wu' else RH; k = min(M, key=lambda q: abs(q-m))
    if kind == 'wu': x = load(M[k]); s = m-k-WT[k]/100; x[-8000:] *= np.linspace(1, 0, 8000)   # these recordings end early
    else:
        n = int(6*SR); s = m-k; a, b = (pad(load(f'{M[k]}_{q}'), 6)[:n] for q in (4, 2))
        lv = lambda y: y/np.sqrt((y[2000:40000]**2).mean())
        x = lv(a) if v < .6 else lv(b)                               # played softer or harder, never mixed
    x = pad(speed(x, s), dur); return v*x/np.sqrt((x[2000:40000]**2).mean())
CH = {'Cm9': [(48, .8), (58, .5), (62, .55), (63, .45), (67, .75)], 'Fm9': [(41, .8), (56, .5), (60, .55), (63, .45), (67, .75)],
      'Abmaj9': [(44, .8), (55, .5), (58, .55), (60, .45), (63, .75)], 'G7b9': [(43, .8), (53, .5), (59, .55), (62, .45), (68, .75)]}
def chord(name, kind, hard=False, dur=3.4, tr=0):
    x = np.zeros(int(dur*SR)); at = 0
    for m, v in CH[name]:
        s = note(m+tr, v if not hard else max(v, .61), kind, dur); j = int(at*SR)
        x[j:] += (v/max(v, .61) if hard else 1)*s[:len(x)-j]; at += rng.uniform(.004, .012)
    return unit(x)
def wow(x, d=.0004):
    t = np.arange(len(x))/SR; return np.interp(t+d*np.sin(2*np.pi*.55*t+1)+d*.12*np.sin(2*np.pi*5.5*t), t, x)
def keys_a(c):                       # warm Rhodes, clean, slow tremolo
    x = chord(c, 'rh'); t = np.arange(len(x))/SR
    x = tape(x, 1.5, .1)*(1-.12*(.5-.5*np.cos(2*np.pi*4.3*t))); x = peak(peak(x, 260, -2, .8), 1900, 4, .8)
    return finish(wet(x, .08), 3.4, 50, 9000, .5, hot=1)
def keys_b(c):                       # chopped from a record: played high, slowed down
    x = speed(pad(chord(c, 'rh', True, 3.0, 3), 3.0), -3); x = squash(x, .3, 160)
    x = wow(tape(unit(x), 2.6, .12)); x = peak(peak(x, 180, 2, .8), 1300, 3, .8); x = sampler(unit(x), lo=5200)
    h = rng.standard_normal(len(x)); cr = np.zeros(len(x)); i = rng.integers(0, len(x), 34); cr[i] = rng.normal(0, 1, 34)*rng.random(34)
    x = unit(x)+.0025*bp(h, 300, 6000)+.10*bp(cr, 900, 6000)
    return finish(x, 3.4, 60, 7000, .5, hot=2)
def keys_c(c):                       # Wurlitzer: reedy, a bit of growl
    x = tape(chord(c, 'wu', dur=2.1), 2.8, .1); t = np.arange(len(x))/SR
    x *= 1-.22*(.5-.5*np.cos(2*np.pi*5.4*t)); x = peak(peak(bp(x, hi=6500, order=1), 300, -2, .8), 1500, 2, .8)
    return finish(wet(x, .12), 2.1, 60, 9000, .8, hot=1)

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    made = {'snare-a': snare_a(), 'snare-b': snare_b(), 'snare-c': snare_c(), 'snare-d': snare_d()}
    for k, f in (('a', keys_a), ('b', keys_b), ('c', keys_c)):
        for c in ('Cm9', 'Fm9'): made[f'keys-{k}-{c.lower()}'] = f(c)
    for c in ('Abmaj9', 'G7b9'): made[f'keys-b-{c.lower()}'] = keys_b(c)
    for k, x in made.items(): wavfile.write(f'{OUT}/{k}.wav', SR, np.round(x*32767).astype(np.int16))
