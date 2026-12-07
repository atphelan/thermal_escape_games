"""
Valley Runner - jiggle a particle up and over a range of randomly generated valleys.

Controls
    Left:  Left arrow  or  A          Right: Right arrow or  D
    R  restart (new landscape)    C  clicks on/off    K  kettle on/off    Esc  quit

    You have RUN_TIME seconds. Get as many valleys to the right as you can.

How it plays
    Every fresh key press is a kick. As in Resonance Escape, kick in the
    direction the particle is moving, as it passes the bottom of its valley,
    to pump it higher. Its swing speeds up as it climbs, and later valleys are
    narrower, so the tempo rises as you travel.

    Steering: how long you hold each key sets your lean. Hold Right from your
    right-hand tap right up until your next left-hand tap, and make the left
    taps short jabs; the particle leans right. (Full lean needs Right held about
    30% of a swing longer than Left; less imbalance gives a partial lean.)
    A lean is a steady sideways push, which tilts the valley: the particle
    climbs higher on the side you lean towards and less high on the other.
    Each valley's far crest is usually higher than the one you came over, so
    without a lean you spill back the way you came. Lean is averaged over the
    last two swings, so it is your pattern of long and short holds that
    counts, not any single press. The gauge between the arrows shows it.

    Going over a crest: the lean pauses until the particle first turns round
    in the new valley (so it can tip you over a crest but cannot carry you
    through valley after valley), and the drop costs some energy, so you
    settle below the crest behind you. Slipping backwards costs more.

    The thin line across the valley shows the tilted energy level: where it
    meets the ground on each side is how far the particle will get. When it
    clears a crest, that crest's flag turns green and you are about to go over.

    Rhythm assist (from Resonance Escape): once the tempo is high, if you keep
    tapping at close to the required rate, the particle is pulled into step
    with your taps.

    Sound: clicks on each pass through the valley floor, panned to the key to
    press, rising in pitch as the tempo rises. The kettle boils louder as the
    tempo rises, and whistles when you are about to top a crest.

Physics notes
    As in Resonance Escape, the landscape is the particle's potential energy
    and the particle is drawn on it, so it cannot leave the ground. Each side
    of each valley is a quadratic plus x^8 profile, so the swing tempo rises
    with energy. Friction is proportional to velocity, with a strength that
    scales with the tempo so it takes the same share of energy every swing:
    at any tempo you must land nearly every tap to make headway. A lean is a constant
    force, which adds a linear tilt to the potential.
"""

import bisect
import math
import random
import sys
from collections import deque

import numpy as np
import pygame

# --- Run ---
RUN_TIME = 60.0          # seconds per run

# --- Course ---
F_FIRST = 2.0            # crest tempo of the first valley (swings per second)
F_MAX = 5.5              # crest tempo the course ramps up to (taps/s = 2x)
RAMP_VALLEYS = 12        # valleys taken to reach F_MAX
DEPTH_RANGE = (160, 240) # depth below the crest you entered over (pixels)
RISE_RANGE = (1.05, 1.35)  # far crest height / near crest height, above the floor
DOWNHILL_CHANCE = 0.15   # chance that a valley's far crest is lower (a breather)
FIRST_WIDTH = 300        # half-width of the first valley (pixels); sets the scale
SHAPE_QUAD = 0.20        # quadratic share of the valley profile (rest is x^8)

# --- Player ---
KICK_FRACTION = 0.04     # speed change per tap, as a fraction of a typical crest speed
LOSS_PER_SWING = 0.07    # fraction of energy friction takes each swing
FUMBLE = 0.06            # extra speed lost on a wrong-way tap
LANDING = 0.70           # share of energy kept after dropping over a crest into a new valley
LANDING_BACK = 0.40      # ...and after slipping back over one (stops long slides backwards)
START_ENERGY = 0.25      # first valley's starting swing, as a fraction of its far crest
LEAN_STRENGTH = 0.35     # full lean, as a fraction of the valley's average wall steepness
LEAN_SWINGS = 2          # hold times are averaged over this many whole swings
LEAN_GAIN = 5.0          # how strongly a hold imbalance turns into lean

# --- Rhythm assist ---
ASSIST_MAX = 0.85
ASSIST_FROM = 2.5        # tempo (swings/s) at which the assist starts to fade in...
ASSIST_FULL = 4.5        # ...and is fully on
ASSIST_WINDOW = 0.35
ASSIST_RATE = 0.95

# --- Sound ---
AUDIO_LEAD = 0.030
CLICK_LOW_HZ = 440
KETTLE_VOLUME = 0.7

# --- Screen ---
WIDTH, HEIGHT = 1000, 600
FPS = 120
SUBSTEPS = 8
GROUND_Y = int(HEIGHT * 0.70)   # screen height of the camera's reference level


# ---------------------------------------------------------------------------
# Valley shape and scaling
# ---------------------------------------------------------------------------
def shape(u):
    return SHAPE_QUAD * u * u + (1 - SHAPE_QUAD) * u**8


def dshape(u):
    return 2 * SHAPE_QUAD * u + 8 * (1 - SHAPE_QUAD) * u**7


def _crest_integral():
    th = (np.arange(256) + 0.5) * (math.pi / 2) / 256
    s = np.sin(th)
    series = sum(s ** (2 * j) for j in range(4))
    return float((1 / np.sqrt(SHAPE_QUAD + (1 - SHAPE_QUAD) * series)).sum() * (math.pi / 2) / 256)


J_CREST = _crest_integral()
_D_REF = 0.5 * sum(DEPTH_RANGE) * 0.5 * sum(RISE_RANGE)
# Crest tempo of a valley: f = sqrt(2 G D) / (4 w J). Choose G so that the
# first valley, at typical depth, has half-width FIRST_WIDTH.
G = (FIRST_WIDTH * 4 * J_CREST * F_FIRST) ** 2 / (2 * _D_REF)
KICK = KICK_FRACTION * math.sqrt(2 * G * _D_REF)
# Small-swing tempo at the bottom of the first valley (the slowest the game gets)
F_REST = F_FIRST * 4 * J_CREST * math.sqrt(SHAPE_QUAD) / (2 * math.pi)


def width_for(depth, tempo):
    return math.sqrt(2 * G * depth) / (4 * J_CREST * tempo)


# ---------------------------------------------------------------------------
# Terrain
# ---------------------------------------------------------------------------
class Valley:
    __slots__ = ("n", "c", "w", "b", "dl", "dr")

    def __init__(self, n, c, w, b, dl, dr):
        self.n, self.c, self.w, self.b, self.dl, self.dr = n, c, w, b, dl, dr

    @property
    def left(self):
        return self.c - self.w

    @property
    def right(self):
        return self.c + self.w

    def depth(self, side):
        return self.dr if side > 0 else self.dl

    def lean_force(self, lean, rel_energy):
        """Sideways push from a lean in -1..1. It scales with how energetic the
        swing is (relative to the valley's average crest), so it gently shifts a
        small swing and strongly tilts a big one."""
        mean_depth = 0.5 * (self.dl + self.dr)
        hot = max(0.0, min(1.0, rel_energy / (0.6 * mean_depth)))
        return lean * LEAN_STRENGTH * G * mean_depth / self.w * hot

    def equilibrium(self, terrain, push):
        """Where the slope balances the push: the centre of the swing."""
        lo, hi = self.left, self.right
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if G * terrain.slope(mid) < push:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)


class Terrain:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        d = 200.0
        first = Valley(0, 0.0, FIRST_WIDTH, 0.0, 6 * d, d * 1.25)   # tall wall behind
        self.valleys = [first]
        self.lefts = [first.left]
        self.extend(30)

    def extend(self, count):
        for _ in range(count):
            prev = self.valleys[-1]
            n = prev.n + 1
            crest_h = prev.b + prev.dr
            crest_x = prev.right
            dl = self.rng.uniform(*DEPTH_RANGE)
            if self.rng.random() < DOWNHILL_CHANCE:
                rise = self.rng.uniform(0.75, 0.95)
            else:
                rise = self.rng.uniform(*RISE_RANGE)
            dr = dl * rise
            ramp = min(1.0, n / RAMP_VALLEYS)
            tempo = (F_FIRST * (F_MAX / F_FIRST) ** ramp) * self.rng.uniform(0.93, 1.05)
            tempo = min(tempo, F_MAX)
            w = width_for(max(dl, dr), tempo)
            v = Valley(n, crest_x + w, w, crest_h - dl, dl, dr)
            self.valleys.append(v)
            self.lefts.append(v.left)

    def valley_at(self, x):
        while x > self.valleys[-1].left - 3 * WIDTH:
            self.extend(10)
        k = bisect.bisect_right(self.lefts, x) - 1
        return self.valleys[max(0, k)]

    def height(self, x):
        v = self.valley_at(x)
        u = (x - v.c) / v.w
        return v.b + (v.dr if u > 0 else v.dl) * shape(abs(u))

    def slope(self, x):
        v = self.valley_at(x)
        u = (x - v.c) / v.w
        d = v.dr if u > 0 else v.dl
        return math.copysign(d * dshape(abs(u)) / v.w, u)


# ---------------------------------------------------------------------------
# Particle
# ---------------------------------------------------------------------------
def friction_rate(tempo):
    """Linear friction coefficient that removes LOSS_PER_SWING of the energy per
    swing at this tempo (a fixed quality factor). On these steep-walled valleys
    about 80% of the energy is kinetic on average, hence the 1.6."""
    return LOSS_PER_SWING * tempo / 1.6


def accel(terrain, x, v, push, gamma):
    return -G * terrain.slope(x) + push - gamma * v


def step(terrain, x, v, push, dt, gamma):
    v += accel(terrain, x, v, push, gamma) * dt
    x += v * dt
    return x, v


def shift_along_orbit(terrain, x, v, push, dt):
    """Slide along the current swing by dt (either sign), ignoring friction.
    Velocity Verlet is time-reversible, so a negative dt runs it backwards."""
    n = max(1, int(abs(dt) / 0.0005))
    h = dt / n
    for _ in range(n):
        v += 0.5 * h * (-G * terrain.slope(x) + push)
        x += h * v
        v += 0.5 * h * (-G * terrain.slope(x) + push)
    return x, v


def predict_crossing(terrain, x, v, push, centre, gamma, horizon=1.6, dt=1 / 500):
    """Time until the particle next passes the centre of its swing, and its
    direction then. (None, 0) if it leaves the valley first or never gets there."""
    vall = terrain.valley_at(x)
    side = x - centre
    t = 0.0
    while t < horizon:
        x, v = step(terrain, x, v, push, dt, gamma)
        t += dt
        if x < vall.left or x > vall.right:
            return None, 0
        if (x - centre) * side <= 0:
            return t, (1 if v > 0 else -1)
    return None, 0


# ---------------------------------------------------------------------------
# Sound (same synthesis as Resonance Escape)
# ---------------------------------------------------------------------------
def _stereo(mono, left=1.0, right=1.0):
    mono = np.clip(mono, -1, 1)
    return pygame.sndarray.make_sound(np.ascontiguousarray(
        np.column_stack([mono * left * 32000, mono * right * 32000]).astype(np.int16)))


def _band_noise(n, rate, lo, hi, rng):
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / rate)
    spec[(f < lo) | (f > hi)] = 0
    out = np.fft.irfft(spec, n)
    return out / (np.abs(out).max() + 1e-9)


class Audio:
    def __init__(self):
        self.ok = False
        self.clicks_on = True
        self.kettle_on = True
        self.end_time = 0.0
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(44100, -16, 2, 256)
            rate = pygame.mixer.get_init()[0]
            pygame.mixer.set_num_channels(24)
            pygame.mixer.set_reserved(2)
            self.boil_ch = pygame.mixer.Channel(0)
            self.whistle_ch = pygame.mixer.Channel(1)
            rng = np.random.default_rng(7)

            n = int(0.05 * rate)
            t = np.arange(n) / rate
            self.click_l, self.click_r = [], []
            for k in range(25):
                f = CLICK_LOW_HZ * 2 ** (k / 12)
                tone = (np.sin(2 * math.pi * f * t) + 0.3 * np.sin(4 * math.pi * f * t)) / 1.3
                tone *= np.exp(-t / 0.018) * np.minimum(1, t / 0.001) * 0.8
                self.click_l.append(_stereo(tone, 1.0, 0.15))
                self.click_r.append(_stereo(tone, 0.15, 1.0))

            n = 3 * rate
            roar = _band_noise(n, rate, 80, 700, rng)
            hiss = _band_noise(n, rate, 2500, 7000, rng)
            wobble = 0.6 + 0.4 * np.sin(2 * math.pi * 2 * np.arange(n) / rate)
            boil = 0.55 * roar * wobble + 0.25 * hiss
            bt = np.arange(int(0.03 * rate)) / rate
            for _ in range(140):
                f0 = rng.uniform(250, 900)
                pop = np.sin(2 * math.pi * f0 * bt * (1 + 8 * bt)) * np.exp(-bt / 0.006)
                idx = (rng.integers(0, n) + np.arange(len(pop))) % n
                boil[idx] += rng.uniform(0.2, 0.6) * pop
            self.boil = _stereo(0.8 * boil / np.abs(boil).max())

            n = rate
            tt = np.arange(n) / rate
            phase = 2 * math.pi * 2000 * tt + 2.0 * np.sin(2 * math.pi * 6 * tt)
            whistle = np.sin(phase) + 0.15 * np.sin(2 * phase) + 0.15 * _band_noise(n, rate, 1500, 3000, rng)
            self.whistle = _stereo(0.6 * whistle / np.abs(whistle).max())

            self.boil_ch.play(self.boil, loops=-1)
            self.whistle_ch.play(self.whistle, loops=-1)
            self.boil_ch.set_volume(0)
            self.whistle_ch.set_volume(0)
            self.ok = True
        except Exception:
            pass

    def click(self, direction, heat):
        if self.ok and self.clicks_on:
            k = int(round(max(0.0, min(1.0, heat)) * 24))
            (self.click_r if direction > 0 else self.click_l)[k].play()

    def update(self, heat, whistle, done, dt):
        if not self.ok:
            return
        if not self.kettle_on:
            self.boil_ch.set_volume(0)
            self.whistle_ch.set_volume(0)
            return
        if done:
            self.end_time += dt
            fade = max(0.0, 1 - self.end_time / 2.0)
            self.boil_ch.set_volume(KETTLE_VOLUME * 0.5 * fade)
            self.whistle_ch.set_volume(0)
            return
        self.end_time = 0.0
        self.boil_ch.set_volume(KETTLE_VOLUME * max(0.0, (heat - 0.1) / 0.9) ** 2)
        self.whistle_ch.set_volume(KETTLE_VOLUME * 0.6 * whistle ** 2)


class SilentAudio:
    ok = False
    clicks_on = kettle_on = False

    def click(self, *a):
        pass

    def update(self, *a):
        pass


# ---------------------------------------------------------------------------
# Game
# ---------------------------------------------------------------------------
class Game:
    def __init__(self, seed=None):
        self.reset(seed)

    def reset(self, seed=None):
        self.terrain = Terrain(seed)
        first = self.terrain.valleys[0]
        self.x = first.c
        self.v = math.sqrt(2 * G * START_ENERGY * first.dr)    # a swing to follow
        self.t = 0.0
        self.done = False
        self.held = (False, False)
        self.lean_avg = 0.0
        self.hold_hist = deque(maxlen=FPS * 4)
        self.lean = 0.0
        self.push = 0.0
        self.landing = None       # energy share to keep at the next pass through the centre
        self.lean_live = True     # off from going over a crest until the first turnaround
        self.centre = first.c
        self.furthest = 0
        self.tap_times = []
        self.last_cross = {-1: -1e9, 1: -1e9}
        self.halves = deque(maxlen=4)
        self.prev_cross_t = None
        self.prev_turn_t = None
        self.last_turn_t = -1e9
        self.valley_n = 0
        self.assist_now = 0.0
        self.recent = deque(maxlen=12)
        self.flash = {-1: (0.0, None), 1: (0.0, None)}
        self.cue = {-1: 0.0, 1: 0.0}
        self.pred = (None, 0)
        self.pred_age = 0
        self.clicked_for = None
        self.trail = deque(maxlen=40)
        self.cam_x = self.x
        self.cam_h = 0.0

    # --- derived quantities ---
    def valley(self):
        return self.terrain.valley_at(self.x)

    def rel_energy(self):
        """Kinetic + potential energy above the current valley floor (per unit G: pixels)."""
        vall = self.valley()
        return 0.5 * self.v**2 / G + self.terrain.height(self.x) - vall.b

    def tempo(self):
        """Swings per second, measured from recent turnarounds (which, unlike
        the centre of the swing, a lean does not move)."""
        if len(self.halves) >= 2 and self.t - self.last_turn_t < 1.5:
            return 1.0 / (2 * sum(self.halves) / len(self.halves))
        return F_REST

    def heat(self):
        return max(0.0, min(1.0, math.log(self.tempo() / F_REST) / math.log(F_MAX / F_REST)))

    def crest_reach(self):
        """For each side, how high the tilted energy level reaches at that crest,
        as a fraction of the crest's height above the floor (1 = going over)."""
        vall = self.valley()
        f = self.push / G
        e_tilt = self.rel_energy() - f * (self.x - vall.c)
        out = {}
        for side in (-1, 1):
            out[side] = (e_tilt + f * side * vall.w) / vall.depth(side)
        return out, e_tilt, f

    # --- input ---
    def set_held(self, left, right):
        self.held = (left, right)

    def assist_strength(self):
        tempo = self.tempo()
        ramp = max(0.0, min(1.0, (tempo - ASSIST_FROM) / (ASSIST_FULL - ASSIST_FROM)))
        if ramp == 0 or len(self.tap_times) < 4:
            return 0.0
        span = self.tap_times[-1] - self.tap_times[0]
        if span <= 0 or self.t - self.tap_times[-1] > 0.5:
            return 0.0
        rate = (len(self.tap_times) - 1) / span
        keeping_up = max(0.0, min(1.0, (rate / (2 * tempo) - (ASSIST_RATE - 0.1)) / 0.1))
        return ASSIST_MAX * ramp * keeping_up

    def handle_tap(self, direction):
        if self.done:
            return
        self.tap_times = (self.tap_times + [self.t])[-6:]
        period = 1.0 / self.tempo()

        # Rhythm assist
        self.assist_now = self.assist_strength()
        if self.assist_now > 0:
            late = self.t - self.last_cross[direction]
            t_next, d_next = predict_crossing(self.terrain, self.x, self.v, self.push, self.centre,
                                             friction_rate(self.tempo()))
            early = math.inf if t_next is None else (t_next if d_next == direction else t_next + 0.5 * period)
            err = late if late < early else -early
            if abs(err) < ASSIST_WINDOW * period:
                self.x, self.v = shift_along_orbit(self.terrain, self.x, self.v, self.push,
                                                   -self.assist_now * err)

        # Kick
        best = KICK * math.sqrt(2 * G * max(self.rel_energy(), 1.0))
        e0 = self.rel_energy()
        moving_with = direction * self.v > 0
        self.v += direction * KICK
        if not moving_with:
            self.v *= 1 - FUMBLE
        q = max(-1.0, min(1.0, G * (self.rel_energy() - e0) / best))
        self.recent.append(q)
        colour = (60, 190, 90) if q > 0.7 else (230, 180, 40) if q > 0.2 else (220, 60, 50)
        self.flash[direction] = (0.12, colour)
        self.pred_age = 99   # re-predict next frame

    # --- update ---
    def update(self, dt, audio):
        if self.done:
            audio.update(0, 0, True, dt)
            return

        # Lean: (time right held) - (time left held), averaged over whole swings.
        # Averaging over exactly a swing keeps the lean steady through each
        # swing, so it tilts the valley without secretly pumping energy.
        self.hold_hist.append((1 if self.held[1] else 0) - (1 if self.held[0] else 0))
        n = max(1, min(len(self.hold_hist), int(round(LEAN_SWINGS * FPS / self.tempo()))))
        recent = list(self.hold_hist)[-n:]
        self.lean_avg = sum(recent) / n
        self.lean = max(-1.0, min(1.0, LEAN_GAIN * self.lean_avg))
        vall = self.valley()
        self.push = vall.lean_force(self.lean, self.rel_energy()) if self.lean_live else 0.0
        self.centre = vall.equilibrium(self.terrain, self.push)

        gamma = friction_rate(self.tempo())
        h = dt / SUBSTEPS
        for _ in range(SUBSTEPS):
            vall = self.terrain.valley_at(self.x)
            before = self.x - self.centre
            v_before = self.v
            self.x, self.v = step(self.terrain, self.x, self.v, self.push, h, gamma)
            self.t += h
            if v_before * self.v < 0:
                self.lean_live = True
                if self.prev_turn_t is not None:
                    self.halves.append(self.t - self.prev_turn_t)
                self.prev_turn_t = self.t
                self.last_turn_t = self.t
            now_vall = self.terrain.valley_at(self.x)
            if now_vall is not vall:
                # Went over a crest: start fresh in the new valley. The lean
                # pauses until the particle turns round, so it tips you over a
                # crest but cannot keep powering you through valley after valley.
                # The landing also costs energy (taken at the first pass through
                # the bottom, where it is all kinetic), so you settle below the
                # crest behind you rather than swinging straight back over it.
                self.lean_live = False
                self.push = 0.0
                self.landing = LANDING if now_vall.n > vall.n else LANDING_BACK
                self.centre = now_vall.equilibrium(self.terrain, 0.0)
                self.prev_cross_t = None
                self.prev_turn_t = None   # keep the tempo estimate; it changes gradually
                self.last_cross = {-1: -1e9, 1: -1e9}
                self.pred_age = 99
                continue
            after = self.x - self.centre
            if before * after < 0:
                if self.landing is not None:
                    self.v *= math.sqrt(self.landing)
                    self.landing = None
                d = 1 if self.v > 0 else -1
                self.last_cross[d] = self.t
                self.prev_cross_t = self.t

        vall = self.valley()
        self.valley_n = vall.n
        self.furthest = max(self.furthest, vall.n)
        if self.t - (self.tap_times[-1] if self.tap_times else -1e9) > 0.5:
            self.assist_now = 0.0

        # Cues for the next pass through the floor
        self.pred_age += 1
        if self.pred_age >= 2:
            t_next, d = predict_crossing(self.terrain, self.x, self.v, self.push, self.centre,
                                             friction_rate(self.tempo()))
            self.pred = (None if t_next is None else self.t + t_next, d)
            self.pred_age = 0
        self.cue = {-1: 0.0, 1: 0.0}
        when, d = self.pred
        if when is not None:
            to_go = when - self.t
            half = 0.5 / self.tempo()
            self.cue[d] = max(0.0, min(1.0, 1 - to_go / (0.5 * half)))
            key = round(when, 2)
            if to_go <= AUDIO_LEAD and self.clicked_for != key and self.rel_energy() > 2:
                audio.click(d, self.heat())
                self.clicked_for = key

        reach, _, _ = self.crest_reach()
        whistle = max(0.0, min(1.0, (max(reach.values()) - 0.85) / 0.15))
        audio.update(self.heat(), whistle, False, dt)

        for d in (-1, 1):
            left, colour = self.flash[d]
            self.flash[d] = (max(0.0, left - dt), colour)

        self.trail.append((self.x, self.terrain.height(self.x)))

        # Camera eases towards the particle's valley
        self.cam_x += (self.x - self.cam_x) * min(1.0, dt * 4)
        target_h = vall.b + 0.5 * min(vall.dl, vall.dr)
        self.cam_h += (target_h - self.cam_h) * min(1.0, dt * 2)

        if self.t >= RUN_TIME:
            self.done = True


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def heat_colour(h):
    h = max(0.0, min(1.0, h))
    stops = [(0.0, (60, 110, 255)), (0.5, (170, 70, 200)), (0.8, (240, 90, 40)), (1.0, (255, 210, 60))]
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if h <= b:
            f = (h - a) / (b - a)
            return tuple(int(u + (w - u) * f) for u, w in zip(ca, cb))
    return stops[-1][1]


def make_sky():
    sky = pygame.Surface((WIDTH, HEIGHT))
    for y in range(HEIGHT):
        f = y / HEIGHT
        sky.fill((int(28 + 40 * f), int(32 + 50 * f), int(58 + 70 * f)), (0, y, WIDTH, 1))
    return sky


def to_screen(game, x, h):
    return WIDTH / 2 + (x - game.cam_x), GROUND_Y - (h - game.cam_h)


def draw(screen, fonts, game, sky, best_score, audio):
    big, small = fonts
    screen.blit(sky, (0, 0))
    terr = game.terrain

    # Distant hills (parallax)
    pts = [(0, HEIGHT)]
    for sx in range(0, WIDTH + 8, 8):
        wx = (sx - WIDTH / 2) + game.cam_x * 0.3
        pts.append((sx, GROUND_Y - 120 - 40 * math.sin(wx / 170) - 25 * math.sin(wx / 61 + 1)))
    pts.append((WIDTH, HEIGHT))
    pygame.draw.polygon(screen, (44, 52, 84), pts)

    # Ground
    pts = [(0, HEIGHT)]
    for sx in range(0, WIDTH + 3, 3):
        wx = game.cam_x + (sx - WIDTH / 2)
        pts.append(to_screen(game, wx, terr.height(wx)))
    pts.append((WIDTH, HEIGHT))
    pygame.draw.polygon(screen, (34, 40, 46), pts)
    pygame.draw.lines(screen, (190, 200, 210), False, pts[1:-1], 2)

    # Crest flags and the tilted energy line
    vall = game.valley()
    reach, e_tilt, f = game.crest_reach()
    for v in terr.valleys:
        sx, sy = to_screen(game, v.right, v.b + v.dr)
        if -50 < sx < WIDTH + 50:
            going = (v is vall and reach[1] >= 1)
            col = (80, 210, 110) if going or v.n < game.valley_n else (220, 220, 230)
            pygame.draw.line(screen, col, (sx, sy), (sx, sy - 34), 2)
            pygame.draw.polygon(screen, col, [(sx, sy - 34), (sx + 18, sy - 28), (sx, sy - 22)])
            screen.blit(small.render(str(v.n + 1), True, col), (sx + 4, sy - 54))
    sx, sy = to_screen(game, vall.left, vall.b + vall.dl)
    if reach[-1] >= 1:   # about to spill back the way you came
        pygame.draw.line(screen, (230, 90, 70), (sx, sy), (sx, sy - 34), 2)
    hcol = heat_colour(game.heat())
    p1 = to_screen(game, vall.left, vall.b + e_tilt - f * vall.w)
    p2 = to_screen(game, vall.right, vall.b + e_tilt + f * vall.w)
    pygame.draw.line(screen, tuple(int(c * 0.7) for c in hcol), p1, p2, 1)

    # Trail and particle
    for i, (tx, th) in enumerate(game.trail):
        a = (i + 1) / len(game.trail)
        sx, sy = to_screen(game, tx, th)
        pygame.draw.circle(screen, tuple(int(c * a * 0.6) for c in hcol), (int(sx), int(sy - 12)), max(1, int(6 * a)))
    sx, sy = to_screen(game, game.x, terr.height(game.x))
    pygame.draw.circle(screen, hcol, (int(sx), int(sy - 12)), 12)

    # Arrow pads and lean gauge
    pad_y = 70
    for d, cx in ((-1, WIDTH / 2 - 150), (1, WIDTH / 2 + 150)):
        cue = game.cue[d]
        base = 120 + int(100 * cue)
        col = (base, base, min(255, base + 50))
        left, fcol = game.flash[d]
        if left > 0 and fcol:
            col = fcol
        s = 30
        tri = ([(cx - s, pad_y), (cx + s * 0.6, pad_y - s), (cx + s * 0.6, pad_y + s)] if d < 0 else
               [(cx + s, pad_y), (cx - s * 0.6, pad_y - s), (cx - s * 0.6, pad_y + s)])
        pygame.draw.polygon(screen, col, tri)
    gx, gw = WIDTH / 2, 180
    pygame.draw.rect(screen, (70, 75, 90), (gx - gw / 2, pad_y - 6, gw, 12))
    lw = game.lean * gw / 2
    pygame.draw.rect(screen, (240, 200, 90) if game.lean_live else (130, 120, 100),
                     (min(gx, gx + lw), pad_y - 6, abs(lw), 12))
    pygame.draw.line(screen, (230, 230, 230), (gx, pad_y - 10), (gx, pad_y + 10), 2)
    lab = small.render("lean", True, (180, 180, 190))
    screen.blit(lab, (gx - lab.get_width() / 2, pad_y + 12))

    # Readouts
    left_t = max(0.0, RUN_TIME - game.t)
    acc = sum(game.recent) / len(game.recent) if game.recent else 0.0
    line = (f"time {left_t:4.1f}    valley {game.valley_n + 1}  (best this run {game.furthest + 1}, "
            f"record {max(best_score, game.furthest) + 1})    tempo {2 * game.tempo():4.1f} taps/s    timing {acc * 100:3.0f}%")
    screen.blit(small.render(line, True, (220, 220, 230)), (16, 12))
    notes = []
    if game.assist_now > 0.05:
        notes.append(f"rhythm assist {game.assist_now / ASSIST_MAX * 100:3.0f}%")
    if not audio.ok:
        notes.append("no audio device: sound off")
    else:
        if not audio.clicks_on:
            notes.append("clicks off (C)")
        if not audio.kettle_on:
            notes.append("kettle off (K)")
    screen.blit(small.render("     ".join(notes), True, (160, 160, 175)), (16, 34))

    if game.done:
        msg = big.render(f"Time! You reached valley {game.furthest + 1}.   R for a new landscape",
                         True, (250, 250, 250))
        screen.blit(msg, (WIDTH / 2 - msg.get_width() / 2, 140))
    elif game.t < 10:
        hint = small.render("Tap the lit arrow as it passes the bottom. Hold Right a little longer to lean right.",
                            True, (200, 200, 210))
        screen.blit(hint, (WIDTH / 2 - hint.get_width() / 2, 130))


def main():
    pygame.mixer.pre_init(44100, -16, 2, 256)
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Valley Runner")
    clock = pygame.time.Clock()
    fonts = (pygame.font.SysFont(None, 36), pygame.font.SysFont(None, 23))
    sky = make_sky()
    audio = Audio()
    game = Game()
    record = 0

    left_keys = (pygame.K_LEFT, pygame.K_a)
    right_keys = (pygame.K_RIGHT, pygame.K_d)

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    record = max(record, game.furthest)
                    game.reset()
                elif event.key == pygame.K_c:
                    audio.clicks_on = not audio.clicks_on
                elif event.key == pygame.K_k:
                    audio.kettle_on = not audio.kettle_on
                elif event.key in left_keys:
                    game.handle_tap(-1)
                elif event.key in right_keys:
                    game.handle_tap(1)

        keys = pygame.key.get_pressed()
        game.set_held(any(keys[k] for k in left_keys), any(keys[k] for k in right_keys))
        game.update(1.0 / FPS, audio)
        if game.done:
            record = max(record, game.furthest)
        draw(screen, fonts, game, sky, record, audio)
        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()