"""Dubstep sounds in G minor at 140 BPM. Every sample is computed here:
no recordings are used. Usage: python3 make_dubstep.py OUTDIR"""
import sys, os
import numpy as np
from scipy.io import wavfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_boom2 import SR, T, bp, peak, tape, pad, wet, finish
BEAT = 60/140; unit = lambda x: x/np.abs(x).max(); hz = lambda m: 440*2**((m-69)/12)

def saw(ph, f):                      # band-limited: harmonics stop below 15 kHz
    y = np.zeros_like(ph)
    for n in range(1, int(15000/np.min(f))+1): y += np.sin(n*ph)/n*np.clip((15000-n*f)/2000, 0, 1)
    return y*2/np.pi
def lowpass(x, fc, q, band=False):               # moving 12 dB filter (zero-delay state variable)
    g = np.tan(np.pi*np.minimum(fc, 18000)/SR); k = 1/q; a = b = 0.0; y = np.empty_like(x)
    for i, (v, G) in enumerate(zip(x, g)):
        h = (v-(k+G)*a-b)/(1+G*(G+k)); bd = G*h+a; a = G*h+bd; lo = G*bd+b; b = G*bd+lo; y[i] = k*bd if band else lo
    return y

def bass_drop():
    """One bar of wobble that slows down beat by beat while the note sinks."""
    dur = 4*BEAT; t = T(dur); b = t/BEAT
    rate = np.select([b < 1, b < 2, b < 3], [4, 3, 2], 1)        # wobbles per beat
    w = .5-.5*np.cos(2*np.pi*np.cumsum(rate)/SR/BEAT)            # opens and closes, whole cycles in every beat
    m = 31+5*np.exp(-t/.05)-7*np.clip((b-3.35)/.65, 0, 1)**1.6   # snaps onto G, dives at the end
    f = hz(m); ph = 2*np.pi*np.cumsum(f)/SR
    x = .5*saw(ph*1.004, f)+.5*saw(ph*.996+1, f)+.45*saw(2*ph+.5, 2*f)
    x = lowpass(np.tanh(1.4*x), 130*(1+20*w**1.7), 2.2); x = tape(unit(x), 3, .12)
    x = peak(bp(x, 95), 900, 2.5, .8)*(.35+.65*w)
    return finish(.8*unit(x)+.55*np.sin(ph), dur, 28, 9000, .03)

def growl(rough=.35, fm=1.2, rates=(4, 4, 4, 4), top=880, seed=3):
    """Snarling bass. The dirt is in the source (detuned saws, a rasp at half the
    pitch, a little breath) and one filter rakes over it AFTER the drive, so the
    fuzz never piles up on top. rough: rasp; fm: metal; rates: snarls per beat."""
    r = np.random.default_rng(seed); dur = 4*BEAT; t = T(dur); b = t/BEAT
    jit = bp(r.standard_normal(len(t)), hi=60); jit *= .0035/jit.std()      # a throat is never steady
    f = hz(31+5*np.exp(-t/.03))*(1+jit*rough*2); ph = 2*np.pi*np.cumsum(f)/SR
    x = np.zeros_like(t)
    for d, a in ((-.17, .7), (-.06, 1), (.05, 1), (.19, .7)):
        q = ph*2**(d/12)+r.uniform(0, 6.28); x += a*saw(q+fm*.5*np.sin(2*ph+.4), f)
    x += .8*np.sin(3*ph+fm*2*np.sin(ph*1.003)+fm*np.sin(5*ph))             # metal
    x = unit(x)*(1-rough*(.5+.5*np.sin(ph/2+.6*np.sin(ph))))                # rasp: every other cycle weaker
    x = np.tanh(2.2*unit(x)); br = bp(r.standard_normal(len(t)), 300, 3000)
    x = x+.10*rough*br/br.std()*np.abs(x)
    n = np.minimum(b.astype(int), 3); w = .5-.5*np.cos(2*np.pi*np.cumsum(np.array(rates)[n])/SR/BEAT)
    k = np.floor(np.cumsum(np.array(rates)[n])/SR/BEAT).astype(int)
    hi = top*np.array([1, .72, 1.25, .8])[k % 4]                             # no two snarls alike
    fc = 230*(hi/230)**(w**.9)
    y = .8*unit(lowpass(lowpass(x, fc, 3.2), 3*fc+600, .8))+.32*unit(lowpass(x, 2.3*fc, 2, True))
    y = bp(y, 120, 5000, 1); y = peak(unit(y), 480, 2, .8)*(.4+.6*w)
    return finish(unit(y)+.27*np.sin(ph), dur, 28, 6500, .03)
GROWLS = {'growl-a': dict(), 'growl-b': dict(rough=.6, fm=2.2, top=1050), 'growl-c': dict(rates=(4, 2, 3, 4), rough=.45, fm=1.5, top=950)}

def chord(ms=.13, dur=.5):
    t = T(dur); x = np.zeros_like(t)
    for i, m in enumerate((55, 58, 62, 65)):                      # Gm7
        for d in (-.05, .06):
            f = np.full_like(t, hz(m+d)); x += saw(2*np.pi*np.cumsum(f)/SR+i, f)
    x = lowpass(unit(x), 500+3200*np.exp(-t/.05), 1.6)
    return unit(tape(unit(x), 1.6))*np.where(t < ms, 1, np.exp(-(t-ms)/.035))
def dub_stab():
    """Short minor chord thrown into a tape echo, dotted eighths, darker each time."""
    dur = 6*BEAT; dry = pad(chord(), dur); y = dry.copy(); e = dry; n = int(.75*BEAT*SR)
    for i in range(6):
        e = .62*unit(tape(unit(bp(np.r_[np.zeros(n), e[:-n]], 240, 2600-260*i, 1)), 1.3))*np.abs(e).max(); y += e
    return finish(wet(y, .15), dur, 150, 9000, .3)

def laser():
    """A falling zap thrown into the same echo, each repeat darker."""
    dur = 6*BEAT; t = T(.5); f = 95+2300*np.exp(-t/.055)+260*np.exp(-t/.2); ph = 2*np.pi*np.cumsum(f)/SR
    x = np.sin(ph+1.3*np.exp(-t/.09)*np.sin(2.01*ph))*np.exp(-t/.13)*(1-np.exp(-t/.0015))
    x = unit(tape(unit(x), 1.8)); y = pad(x, dur); e = y.copy(); n = int(.75*BEAT*SR)
    for i in range(6):
        e = .56*unit(tape(unit(bp(np.r_[np.zeros(n), e[:-n]], 220, 3000-330*i, 1)), 1.2))*np.abs(e).max(); y = y+e
    return finish(wet(y, .15), dur, 70, 7000, .3)

if __name__ == '__main__':
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    for k, x in {**{k: growl(**v) for k, v in GROWLS.items()}, 'bass-drop': bass_drop(), 'dub-stab': dub_stab(), 'laser': laser()}.items():
        wavfile.write(f'{out}/{k}.wav', SR, np.round(x*32767).astype(np.int16)); print(k, round(len(x)/SR, 2), 's')
