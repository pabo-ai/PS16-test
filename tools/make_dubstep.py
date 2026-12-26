"""Four dubstep sounds in G minor at 140 BPM. Every sample is computed here:
no recordings are used. Usage: python3 make_dubstep.py OUTDIR"""
import sys, os
import numpy as np
from scipy.io import wavfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_boom2 import SR, T, bp, peak, tape, pad, wet, finish, kick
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

def growl():
    """A bass that talks: two moving resonances sing ow-ah-ee over a clean sub.
    The mouth does the work, so it needs no heavy distortion."""
    dur = 4*BEAT; t = T(dur); b = t/BEAT; f = hz(31+4*np.exp(-t/.04)); ph = 2*np.pi*np.cumsum(f)/SR
    x = saw(ph, f)+.7*saw(ph*1.006+2, f)+.5*np.sin(2*ph+1.5*np.sin(ph))
    w = .5-.5*np.cos(2*np.pi*2*b)                                # one word every half beat
    e = np.where(np.floor(b*2) % 4 == 3, 1.0, .55)*w              # every fourth opens to "ee"
    mouth = lambda a, m, z: a*(m/a)**np.clip(2*e, 0, 1)*(z/m)**np.clip(2*e-1, 0, 1)
    x = tape(unit(x), 1.1, .06)
    y = unit(lowpass(x, mouth(260, 680, 340), 4.5, True))+.7*unit(lowpass(x, mouth(620, 1150, 2100), 6, True))
    y = y+.35*unit(lowpass(x, 300+1500*w, 1.2)); y = bp(tape(unit(y), .9, .05), 100, 5500, 1)*(.45+.55*w)
    return finish(.85*unit(y)+.46*np.sin(ph), dur, 28, 6500, .03)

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

def rewind():
    """The DJ grabs the record and spins it back: our own beat, played backwards."""
    n = int(8*BEAT*SR); r = np.zeros(n)
    def put(x, b, v): i = int(b*BEAT*SR); r[i:] += v*pad(x, 8*BEAT)[:n-i]
    for b in (0, 2.5, 4, 5.5): put(kick(), b, .8)
    for b in (1, 3, 5, 7): put(chord(), b, .5)
    put(bass_drop(), 0, .6); put(bass_drop(), 4, .6)
    nz = np.random.default_rng(5).standard_normal(int(.13*SR))*np.exp(-T(.13)[:int(.13*SR)]/.05)
    for b in (2, 6): put(bp(nz, 1200, 7000), b, .35)
    dur = 1.65; t = T(dur)
    v = np.where(t < .09, 1-t/.09*1.6, -(.6+5.2*np.sin(np.pi*np.clip((t-.09)/1.5, 0, 1))**1.2*np.exp(-(t-.09)*.35))*np.clip((1.6-t)/.35, 0, 1))
    pos = 7.4*BEAT+np.cumsum(v)/SR; x = np.interp(pos*SR % n, np.arange(n), r)
    rub = bp(np.random.default_rng(6).standard_normal(len(t)), 700, 5000)*np.abs(v)
    return finish(wet(tape(unit(bp(x, 90, 11000))*np.minimum(1, np.abs(v)+.05), 1.5)+.012*rub, .12), dur, 60, 11000, .08)

if __name__ == '__main__':
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    for k, x in {'growl': growl(), 'bass-drop': bass_drop(), 'dub-stab': dub_stab(), 'rewind': rewind()}.items():
        wavfile.write(f'{out}/{k}.wav', SR, np.round(x*32767).astype(np.int16)); print(k, round(len(x)/SR, 2), 's')
