"""Physically-modelled one-shots for the BOOM BAP trial kit. All sound is
computed here: no recordings are used. Usage: python3 make_boom2.py OUTDIR
(needs numpy and scipy)"""
import sys, os
import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt, fftconvolve, resample_poly
from scipy.io import wavfile

SR = 44100
OS = 2                      # oversampling for the non-linear stages
rng = np.random.default_rng(16)
T = lambda s, sr=SR: np.arange(int(s*sr))/sr

def bp(x, lo=None, hi=None, order=2, sr=SR):
    if lo and hi: sos = butter(order, [lo, hi], 'band', fs=sr, output='sos')
    elif lo:      sos = butter(order, lo, 'high', fs=sr, output='sos')
    else:         sos = butter(order, hi, 'low', fs=sr, output='sos')
    return sosfilt(sos, x)

def peak(x, f, db, q=1.0, sr=SR):
    A = 10**(db/40); w = 2*np.pi*f/sr; a = np.sin(w)/(2*q); c = np.cos(w)
    b = np.array([1+a*A, -2*c, 1-a*A]); d = np.array([1+a/A, -2*c, 1-a/A])
    return sosfilt(np.r_[b/d[0], d/d[0]][None, :], x)

def tape(x, drive=1.5, bias=.08):
    """Gentle asymmetric saturation, oversampled so it does not alias."""
    y = resample_poly(x, 4, 1)
    y = np.tanh(drive*y+bias)-np.tanh(bias)
    y = resample_poly(y, 1, 4)[:len(x)]/np.tanh(drive)
    return bp(y, 18, order=1)

def pad(x, s):
    n = int(s*SR); return np.pad(x, (0, max(0, n-len(x))))[:n]

def room(rt=.32, size=(4.6, 3.7, 2.7), seed=3):
    """Small wooden room: image-source reflections, then a diffuse tail that
    loses its highs faster than its lows."""
    r = np.random.default_rng(seed); n = int(rt*1.5*SR); h = np.zeros(n)
    src = np.array([1.9, 1.5, .6]); mic = np.array([3.0, 2.3, 1.5]); L = np.array(size)
    for i in np.ndindex(5, 5, 5):
        k = np.array(i)-2
        for s in np.ndindex(2, 2, 2):
            p = (1-2*np.array(s))*src+2*k*L; d = np.linalg.norm(p-mic)
            m = np.abs(2*k-np.array(s)).sum()
            if m == 0: continue
            j = int((d-1.6)/343*SR)
            if 0 < j < n: h[j] += .74**m/d*r.choice([1, 1, -1])
    h = bp(h, hi=6500, order=1)
    t = np.arange(n)/SR; tail = np.zeros(n)
    for lo, hi, k in ((90, 300, 1.15), (300, 1000, 1.0), (1000, 3500, .8), (3500, 9000, .5)):
        tail += bp(r.standard_normal(n), lo, hi)*10**(-3*t/(rt*k))
    tail *= np.clip(t/.012, 0, 1)
    return h/np.sqrt((h**2).sum())+.55*tail/np.sqrt((tail**2).sum())

ROOM = room()
def wet(x, amt): return x+amt*fftconvolve(x, ROOM)[:len(x)]

def finish(x, dur, lo=25, hi=15000, fade=.03, floor=0.0, hot=0):
    x = pad(x, dur); x = bp(bp(x, lo), hi=hi)
    if floor: x = x+floor*bp(rng.standard_normal(len(x)), 200, 6000)*np.abs(x).max()
    if hot:                                # sampled hot: only the peaks round off
        y = resample_poly(x/np.abs(x).max()*10**(hot/20), 4, 1)
        x = resample_poly(y/(1+np.abs(y)**4)**.25, 1, 4)[:len(x)]
    f = int(fade*SR); x[-f:] *= .5+.5*np.cos(np.linspace(0, np.pi, f))
    x[:16] *= np.linspace(0, 1, 16)
    return x/np.abs(x).max()*.912

# ---------------------------------------------------------------- kick
def kick():
    dur = .75; t = T(dur); x = np.zeros_like(t)
    # head modes: tension rises on impact, so each mode glides down
    for r, a, d in ((1, 1, .16), (1.59, .34, .085), (2.14, .2, .055), (2.30, .13, .05),
                    (2.65, .12, .04), (2.92, .1, .034), (3.5, .07, .026), (4.06, .05, .02)):
        f = 54*r*(1+.55*np.exp(-t/.011)+.10*np.exp(-t/.07))
        x += a*np.sin(2*np.pi*np.cumsum(f)/SR+rng.uniform(0, .5))*np.exp(-t/d)*(1-np.exp(-t/.0012))
    # resonant front head, slightly late and detuned
    x += .35*np.sin(2*np.pi*71*t)*np.exp(-t/.1)*(1-np.exp(-t/.012))
    # felt beater: soft contact noise shaped by the batter head
    n = rng.standard_normal(len(t))
    x += .9*bp(n, 1400, 4200)*np.exp(-t/.0045)*(1-np.exp(-t/.0006))
    x += .7*bp(n, 250, 900)*np.exp(-t/.014)
    x = peak(peak(x, 330, -5, .9), 95, 2.5, 1)
    x = tape(wet(x/np.abs(x).max(), .16), 3.0)
    return finish(x, dur, 30, 11000, .12, hot=3)

# ---------------------------------------------------------------- snare
def snare():
    dur = .55; t = T(dur); hd = np.zeros_like(t)
    for r, a, d in ((1, 1, .085), (1.48, .5, .06), (1.79, .55, .055), (2.14, .33, .042), (2.45, .3, .036),
                    (2.93, .24, .03), (3.41, .2, .024), (3.98, .15, .02), (4.7, .12, .016), (5.6, .09, .012)):
        f = 188*r*(1+.09*np.exp(-t/.012))*(1+rng.uniform(-.008, .008))
        hd += a*np.sin(2*np.pi*np.cumsum(f)/SR+rng.uniform(0, 1.2))*np.exp(-t/d)
    # wires: driven by the bottom head, they slap back in short irregular bursts
    env = sosfiltfilt(butter(1, 90, fs=SR, output='sos'), np.abs(hd)); env = np.maximum(env, 0)
    env = np.roll(env, int(.0012*SR)); env[:int(.0012*SR)] = 0
    buzz = .45+.55*np.clip(np.sin(2*np.pi*188*np.cumsum(1+.03*bp(rng.standard_normal(len(t)), hi=200))/SR), 0, 1)
    w = rng.standard_normal(len(t))*(1+.8*np.abs(rng.standard_normal(len(t)))**2)
    ws = bp(w, 900, 7500, 1)*env**.65*buzz + .5*bp(w, 4500, 12500, 1)*env**1.1
    ws = peak(peak(ws, 2300, 3, 1.2), 5200, 2.5, 1.1)
    ws /= np.abs(ws).max()
    stick = bp(rng.standard_normal(len(t)), 900, 7000, 1)*np.exp(-t/.0016)
    x = .50*hd/np.abs(hd).max()+1.15*ws+.6*stick/np.abs(stick).max()
    x = peak(peak(x, 420, -2, 1), 950, 3, .8)
    x = tape(wet(x/np.abs(x).max(), .30), 3.0)
    return finish(x, dur, 95, 11000, .12, hot=8)

# ---------------------------------------------------------------- closed hat
def hat():
    """Two 14\" plates pressed together: hundreds of inharmonic bending modes,
    each with its own decay, instead of filtered noise."""
    dur = .24; t = T(dur); x = np.zeros_like(t)
    for detune in (1, 1.037):
        N = 520; f = 330*detune+np.sort(rng.uniform(0, 1, N))*15200; f *= 1+rng.normal(0, .004, N)
        a = np.exp(-((np.log2(f/5200))/1.15)**2)*rng.rayleigh(.8, N)
        d = .021*(f/6000)**-.35*rng.lognormal(0, .38, N)
        ph = rng.uniform(0, 2*np.pi, N)
        for i in range(N):
            # high modes are fed by the low ones, so they bloom a touch later
            x += a[i]*np.sin(2*np.pi*f[i]*t+ph[i])*np.exp(-t/d[i])*(1-np.exp(-t/(.0003+.0007*f[i]/15000)))
    x /= np.abs(x).max()
    n = rng.standard_normal(len(t))
    # plates rattling against each other just after the hit
    x += .16*bp(n, 5000, 12000, 1)*np.exp(-((t-.009)/.007)**2)
    x += .5*bp(n, 1800, 5200, 1)*np.exp(-t/.0011)
    x = peak(bp(x, 420, order=2), 3300, -3, 1)
    x = tape(wet(x/np.abs(x).max(), .13), 1.2)
    return finish(x, dur, 380, 11500, .07)

# ---------------------------------------------------------------- electric piano
def tine(m, vel, dur):
    """Struck tine in front of a magnetic pickup. The pickup's curved field, not
    an added harmonic, makes the bark: it grows with velocity and fades."""
    sr = SR*OS; t = T(dur, sr); f = 440*2**((m-69)/12)*(1+rng.normal(0, .0006))
    dec = 2.3*(261/f)**.45
    y = np.sin(2*np.pi*f*t)*(.72*np.exp(-t/dec)+.28*np.exp(-t/(dec*.22)))
    y += .10*np.sin(2*np.pi*f*1.0016*t+.7)*np.exp(-t/(dec*1.3))    # tone bar beats slowly
    amp = .24+.55*vel**1.4; y *= amp*(1-np.exp(-t/.0011))
    off = .30+rng.normal(0, .025); gap = .62
    flux = 1/(gap**2+(y-off)**2)
    e = np.gradient(flux)*sr/(2*np.pi*f)
    # upper tine bending modes: the bell at the front of the note
    for r, a, d in ((6.27, .085, .16), (17.5, .03, .045)):
        if f*r < 15000: e += a*vel**1.6*np.sin(2*np.pi*f*r*t+rng.uniform(0, 6))*np.exp(-t/d)*3
    e = resample_poly(e, 1, OS)[:int(dur*SR)]; t = T(dur)[:len(e)]
    k = bp(rng.standard_normal(len(e)), 120, 1100, 1)*np.exp(-t/.009)
    return (e+.20*vel*k)*vel*(261/f)**.12

def keys(notes, dur=3.4):
    x = np.zeros(int(dur*SR)); at = 0
    for i, (m, v) in enumerate(notes):
        s = tine(m, v*rng.uniform(.93, 1.05), dur); j = int(at*SR)
        x[j:] += s[:len(x)-j]; at += rng.uniform(.003, .011)
    x /= np.abs(x).max()
    t = np.arange(len(x))/SR
    env = np.sqrt(np.maximum(sosfiltfilt(butter(1, 12, fs=SR, output='sos'), x*x), 1e-6))
    x = x*np.maximum(env, .05)**-.25; x /= np.abs(x).max()
    x = tape(x, 2.2, .12)
    x *= 1-.07*(.5-.5*np.cos(2*np.pi*4.6*t))                    # slow, shallow tremolo
    x = peak(peak(bp(x, 60), 240, 1.5, .8), 2100, 2.5, .9)
    x = bp(x, hi=5200, order=1)                                  # 12\" speaker
    wow = .00022*np.sin(2*np.pi*.8*t)+.00005*np.sin(2*np.pi*6.3*t)
    x = np.interp(t+wow, t, x)
    return finish(wet(x, .10), dur, 45, 9000, .35, .0012, hot=1.5)

# ---------------------------------------------------------------- upright bass
def bass(m=36, dur=1.9):
    t = T(dur); f0 = 440*2**((m-69)/12); x = np.zeros_like(t)
    glide = 1+.0045*np.exp(-t/.05)                               # string stretches as it is pulled
    pluck = .27
    for n in range(1, 42):
        fn = n*f0*np.sqrt(1+.00011*n*n)
        if fn > 5200: break
        a = np.sin(np.pi*n*pluck)/n**.85*np.exp(-(n/24)**1.3)   # wide, soft finger
        d = 1.25/(1+.16*n+.011*n*n)
        # two planes of vibration: one couples to the bridge and dies first
        ph = 2*np.pi*np.cumsum(fn*glide)/SR; p = rng.uniform(-.25, .25)
        v = .68*np.sin(ph+p)*np.exp(-t/(d*.42))+.40*np.sin(ph*1.0007+p)*np.exp(-t/(d*1.25))
        grow = 1-np.exp(-t/(.0025+.004/n))
        # string settling on the fingerboard keeps the mids singing ("mwah")
        mw = 1+1.1*np.exp(-((n*f0-430)/260)**2)*np.exp(-((t-.13)/.11)**2)
        x += a*v*grow*mw
    x /= np.abs(x).max()
    body = x.copy()
    for f, g, q in ((62, 2.5, 2.2), (104, 3.5, 3), (172, 2.5, 3), (235, -3, 2), (410, 2, 2.5), (780, 2, 2), (1500, 1, 1)):
        body = peak(body, f, g, q)
    nz = rng.standard_normal(len(t))
    fing = .16*bp(nz, 500, 2600, 1)*np.exp(-((t-.004)/.004)**2)  # skin leaving the string
    thump = .30*bp(nz, 70, 260, 1)*np.exp(-t/.022)
    slap = .05*bp(nz, 1200, 3600, 1)*np.exp(-((t-.021)/.004)**2)
    y = body/np.abs(body).max()+fing+thump+slap
    y = tape(wet(y/np.abs(y).max(), .07), 2.6, .18)
    return finish(y, dur, 32, 5500, .25, hot=5)

if __name__ == '__main__':
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    made = {
        '01': kick(), '02': snare(), '03': hat(),
        '09': keys([(48, .62), (58, .55), (62, .6), (63, .5), (67, .72)]),              # Cm9
        '10': keys([(44, .62), (55, .55), (58, .6), (60, .52), (63, .72)]),             # Abmaj9
        '11': keys([(41, .62), (56, .55), (60, .6), (63, .52), (67, .72)]),             # Fm9
        '12': keys([(43, .62), (53, .55), (59, .6), (62, .5), (68, .72)]),              # G7b9
        '13': bass(),
    }
    for k, x in made.items():
        wavfile.write(f'{out}/{k}.wav', SR, np.round(x*32767).astype(np.int16))
        print(k, round(len(x)/SR, 2), 's')
