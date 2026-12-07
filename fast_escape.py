"""
Resonance Escape - tap in time with a trapped particle until it shakes itself free.

Controls
    Left:  Left arrow  or  A
    Right: Right arrow or  D
    R      restart        C   toggle clicks        K   toggle kettle        Esc   quit

    Tip: put one hand on A and the other on the Right arrow. Alternating two
    hands is noticeably faster than alternating two fingers of one hand, and
    the final stage needs around 11 taps per second. Fast!

The idea
    The particle sits in a well whose walls get steeper the higher it climbs
    (a quadratic bottom plus an x^8 term). That makes the swing tempo rise with
    energy: about 0.8 swings per second at rest, 5.5 at the rim. You need to tap
    twice per swing, so the tapping rate climbs from under 2 per second to
    about 11.

    Each tap is a sideways kick. Tapping in the direction the particle is
    moving, right as it passes the centre (where it is fastest), adds the most
    energy. Tapping as it turns round does nothing. Tapping the wrong way takes
    energy away. Holding a key does nothing; only fresh presses count. Friction
    slowly drains energy, so the particle cools back down unless you keep up.

    Your timing window is a fixed fraction of a swing, so it shrinks in
    milliseconds as the tempo rises: about +-300 ms at the start, +-45 ms at
    the end.

    Rhythm assist: in the upper half of the climb, as long as you keep tapping
    at close to the required rate, the particle is pulled into step with you.
    Each tap shifts the particle along its swing (without changing its energy)
    so that its centre crossing moves part of the way towards your tap. Near
    the top, keeping the pace matters more than hitting every beat exactly.
    Slow down and the assist fades out.

    The well is drawn with energy on a log scale (the same scale as the heat
    bar), so each stage of the climb takes up a similar amount of screen.

    Seeing where something is at five swings a second is hard, so three cues
    carry the rhythm:
      1. Arrow pads: the pad for the key you should press lights up each time
         the particle sweeps through the centre that way.
      2. Clicks, panned to the left or right ear, land on each centre crossing.
         Hearing a rhythm is far more precise than watching one. They are
         played slightly early to cancel out audio delay (AUDIO_LEAD). Their
         pitch climbs two octaves, a semitone at a time, as the particle heats.
      Plus a kettle: it starts to simmer around a third of the way up, roars
      louder as you climb, and starts to whistle near the rim.
      3. The particle itself: as it heats up it spreads from a ball into a
         wave packet. The packet's ripples crowd together as it rushes through
         the centre, so its brightest, busiest moment is your cue.
"""

import math
import random
import sys

import numpy as np
import pygame

# --- Difficulty (the main knobs) ---
F_START = 0.8           # swings per second at the bottom of the well
F_ESCAPE = 5.5          # swings per second at the rim (taps per second = 2x this)
KICK = 0.3              # speed change per tap (rim-crossing speed is about 26)
FRICTION = 0.12         # friction rate (1/s); higher = less forgiving
FUMBLE = 0.04           # extra speed lost on a wrong-way tap (fraction)
START_SWING = 0.10      # starting swing as a fraction of the well's half-width
ASSIST_MAX = 0.75       # 0 = no rhythm assist; 1 = particle snaps fully to your taps
ASSIST_FROM = 0.35      # heat at which the assist starts to fade in (reaches full at the rim)
ASSIST_WINDOW = 0.35    # taps within this fraction of a swing of a crossing get assisted
ASSIST_RATE = 0.95      # you get full assist when tapping at this fraction of the required rate
AUDIO_LEAD = 0.030      # seconds to play clicks early, to offset audio delay
CLICK_LOW_HZ = 440      # click pitch at the bottom; rises two octaves to the rim
KETTLE_VOLUME = 0.7     # 0 to 1

# --- Well shape ---
POWER = 8               # steepness of the outer walls (even number)

# --- Screen ---
WIDTH, HEIGHT = 900, 620
FPS = 120               # loop rate; higher means tighter key timing
SUBSTEPS = 6
CX = WIDTH // 2
WELL_BOTTOM_Y = HEIGHT - 70
WELL_HALF_WIDTH = 330   # pixels from centre to rim (x = 1)
WELL_DEPTH = 330        # pixels from bottom to rim


# ---------------------------------------------------------------------------
# Physics
# ---------------------------------------------------------------------------
OMEGA0 = 2 * math.pi * F_START
_THETA = (np.arange(64) + 0.5) * (math.pi / 2) / 64      # midpoint rule nodes
_S = np.sin(_THETA)
_SERIES = sum(_S ** (2 * j) for j in range(POWER // 2))  # 1 + s^2 + ... + s^(p-2)


def _quarter_integrand(amp, c):
    """Integrand of the time-from-centre integral in the substitution x = A sin(theta).

    Using V(A) - V(A sin t) = cos^2 t * [w0^2 A^2 / 2 + c A^p (1 + s^2 + ... )]
    removes the turning-point singularity, so a plain midpoint rule is accurate.
    """
    return amp / np.sqrt(2 * (0.5 * OMEGA0**2 * amp**2 + c * amp**POWER * _SERIES))


def _frequency(amp, c):
    quarter = _quarter_integrand(amp, c).sum() * (math.pi / 2) / 64
    return 1.0 / (4 * quarter)


def _calibrate_c():
    """Choose the x^p coefficient so that a swing reaching the rim has F_ESCAPE."""
    lo, hi = 0.0, 1e6
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _frequency(1.0, mid) < F_ESCAPE else (lo, mid)
    return 0.5 * (lo + hi)


C_WALL = _calibrate_c()


def potential(x):
    return 0.5 * OMEGA0**2 * x * x + C_WALL * x**POWER


def force(x):
    return -(OMEGA0**2 * x + POWER * C_WALL * x ** (POWER - 1))


E_ESCAPE = potential(1.0)


def heat_of(e):
    """0 at rest, 1 at the rim, on a log scale so it climbs steadily."""
    return math.log1p(max(e, 0.0) / E_SCALE) / math.log1p(E_ESCAPE / E_SCALE)


def energy_of(h):
    return E_SCALE * math.expm1(h * math.log1p(E_ESCAPE / E_SCALE))


def amplitude_for_energy(e):
    lo, hi = 0.0, 1.5
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if potential(mid) < e else (lo, mid)
    return 0.5 * (lo + hi)


E_SCALE = 0.3 * potential(START_SWING)


class Particle:
    """A unit-mass particle in the well, with friction and tap kicks."""

    def __init__(self):
        self.x = 0.0
        self.v = 0.0
        self.t = 0.0

    @property
    def energy(self):
        return 0.5 * self.v**2 + potential(self.x)

    def heat(self):
        return heat_of(self.energy)

    def amplitude(self):
        return amplitude_for_energy(self.energy)

    def frequency(self):
        a = self.amplitude()
        return F_START if a < 1e-6 else _frequency(a, C_WALL)

    def swing_speed(self):
        """Speed it would have at the centre with its current energy."""
        return math.sqrt(2 * self.energy)

    def step(self, dt):
        # Semi-implicit Euler with friction proportional to velocity
        self.v += (force(self.x) - FRICTION * self.v) * dt
        self.x += self.v * dt
        self.t += dt

    def shift_along_orbit(self, dt):
        """Move the particle forwards (dt > 0) or backwards in time along its
        current swing, ignoring friction, so its energy is unchanged.
        Velocity Verlet is time-reversible, so negative dt works."""
        n = max(1, int(abs(dt) / 0.0005))
        h = dt / n
        for _ in range(n):
            self.v += 0.5 * h * force(self.x)
            self.x += h * self.v
            self.v += 0.5 * h * force(self.x)

    def tap(self, direction):
        """Kick sideways. Returns the change in energy (positive = good tap)."""
        before = self.energy
        # A fixed kick is worth relatively less as the particle speeds up, but
        # the taps also come faster, so progress stays roughly steady while
        # the timing window shrinks.
        moving_with = direction * self.v > 0
        self.v += direction * KICK
        if not moving_with:
            self.v *= 1 - FUMBLE    # a fumbled tap also costs a little extra speed
        return self.energy - before

    def next_crossing(self):
        """Time until the next pass through the centre, and the direction then."""
        amp = self.amplitude()
        if amp < 1e-6:
            return None, 0
        g = _quarter_integrand(amp, C_WALL)
        dtheta = (math.pi / 2) / 64
        quarter = g.sum() * dtheta
        theta_x = math.asin(min(1.0, abs(self.x) / amp))
        from_centre = g[_THETA < theta_x].sum() * dtheta
        moving_in = self.x * self.v < 0 or self.x == 0
        if moving_in:
            return from_centre, (1 if self.v > 0 else -1)
        # Moving outwards: reach the wall, turn round, come back
        return 2 * quarter - from_centre, (-1 if self.v > 0 else 1)

    def escaped(self):
        return self.energy >= E_ESCAPE


# ---------------------------------------------------------------------------
# Sound
# ---------------------------------------------------------------------------
def _stereo(mono, left=1.0, right=1.0):
    mono = np.clip(mono, -1, 1)
    return pygame.sndarray.make_sound(np.ascontiguousarray(
        np.column_stack([mono * left * 32000, mono * right * 32000]).astype(np.int16)))


def _band_noise(n, rate, lo, hi, rng):
    """Noise limited to lo..hi Hz. Built in the frequency domain, so it loops seamlessly."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / rate)
    spec[(f < lo) | (f > hi)] = 0
    out = np.fft.irfft(spec, n)
    return out / (np.abs(out).max() + 1e-9)


class Audio:
    """Pitched clicks, a boiling kettle and its whistle, all synthesised at start-up."""

    def __init__(self):
        self.ok = False
        self.clicks_on = True
        self.kettle_on = True
        self.whistle_burst = 0.0
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(44100, -16, 2, 256)
            rate = pygame.mixer.get_init()[0]
            pygame.mixer.set_num_channels(24)
            pygame.mixer.set_reserved(2)
            self.boil_ch = pygame.mixer.Channel(0)
            self.whistle_ch = pygame.mixer.Channel(1)
            rng = np.random.default_rng(7)

            # Clicks: 25 semitones (two octaves), each a short plucked tone
            n = int(0.05 * rate)
            t = np.arange(n) / rate
            self.click_l, self.click_r = [], []
            for k in range(25):
                f = CLICK_LOW_HZ * 2 ** (k / 12)
                tone = (np.sin(2 * math.pi * f * t) + 0.3 * np.sin(4 * math.pi * f * t)) / 1.3
                tone *= np.exp(-t / 0.018) * np.minimum(1, t / 0.001) * 0.8
                self.click_l.append(_stereo(tone, 1.0, 0.15))
                self.click_r.append(_stereo(tone, 0.15, 1.0))

            # Boiling: low roar + hiss + random bubble pops, 3 s seamless loop
            n = 3 * rate
            roar = _band_noise(n, rate, 80, 700, rng)
            hiss = _band_noise(n, rate, 2500, 7000, rng)
            wobble = 0.6 + 0.4 * np.sin(2 * math.pi * 2 * np.arange(n) / rate)   # 2 Hz, fits the loop
            boil = 0.55 * roar * wobble + 0.25 * hiss
            bt = np.arange(int(0.03 * rate)) / rate
            for _ in range(140):
                f0 = rng.uniform(250, 900)
                pop = np.sin(2 * math.pi * f0 * bt * (1 + 8 * bt)) * np.exp(-bt / 0.006)
                i = rng.integers(0, n)
                idx = (i + np.arange(len(pop))) % n                          # wrap round the loop
                boil[idx] += rng.uniform(0.2, 0.6) * pop
            self.boil = _stereo(0.8 * boil / np.abs(boil).max())

            # Whistle: 2 kHz tone with 6 Hz vibrato and a breathy edge, 1 s loop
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
            pass  # no audio device: play silently

    def click(self, direction, heat):
        if not (self.ok and self.clicks_on):
            return
        k = int(round(max(0.0, min(1.0, heat)) * 24))
        (self.click_r if direction > 0 else self.click_l)[k].play()

    def update(self, heat, done, dt):
        if not self.ok:
            return
        if not self.kettle_on:
            self.boil_ch.set_volume(0)
            self.whistle_ch.set_volume(0)
            return
        if done:
            # Full whistle for a moment, then let it die away
            self.whistle_burst += dt
            fade = max(0.0, 1 - self.whistle_burst / 3.0)
            self.boil_ch.set_volume(KETTLE_VOLUME * fade)
            self.whistle_ch.set_volume(KETTLE_VOLUME * fade)
            return
        self.whistle_burst = 0.0
        boil = max(0.0, (heat - 0.3) / 0.7) ** 2
        whistle = max(0.0, (heat - 0.85) / 0.15) ** 2 * 0.6
        self.boil_ch.set_volume(KETTLE_VOLUME * boil)
        self.whistle_ch.set_volume(KETTLE_VOLUME * whistle)


# ---------------------------------------------------------------------------
# Game
# ---------------------------------------------------------------------------
class Game:
    def __init__(self):
        self.reset()

    def reset(self):
        self.p = Particle()
        self.p.v = math.sqrt(2 * potential(START_SWING))   # small swing to follow
        self.done = False
        self.escape_time = None
        self.burst = 0.0
        self.best_heat = 0.0
        self.flash = {-1: (0, None), 1: (0, None)}   # direction -> (time left, colour)
        self.cue = {-1: 0.0, 1: 0.0}
        self.clicked_for = None
        self.recent = []                 # quality of recent taps, -1..1
        self.tap_times = []
        self.last_cross = {-1: -1e9, 1: -1e9}   # time of last centre crossing each way
        self.assist_now = 0.0

    def assist_strength(self):
        """How strongly the particle is pulled into step with your taps (0..ASSIST_MAX)."""
        ramp = max(0.0, min(1.0, (self.p.heat() - ASSIST_FROM) / (1 - ASSIST_FROM)))
        if ramp == 0 or len(self.tap_times) < 4:
            return 0.0
        span = self.tap_times[-1] - self.tap_times[0]
        if span <= 0 or self.p.t - self.tap_times[-1] > 0.5:
            return 0.0
        rate = (len(self.tap_times) - 1) / span
        need = 2 * self.p.frequency()
        keeping_up = max(0.0, min(1.0, (rate / need - (ASSIST_RATE - 0.1)) / 0.1))
        return ASSIST_MAX * ramp * keeping_up

    def timing_error(self, direction):
        """Signed time from the nearest centre crossing in this direction to now.
        Positive = tap came after the crossing (late), negative = early."""
        period = 1.0 / self.p.frequency()
        late = self.p.t - self.last_cross[direction]
        t_next, d_next = self.p.next_crossing()
        if t_next is None:
            return None, period
        early = t_next if d_next == direction else t_next + 0.5 * period
        return (late if late < early else -early), period

    def handle_tap(self, direction, audio=None):
        if self.done:
            return
        self.tap_times = (self.tap_times + [self.p.t])[-6:]

        # Rhythm assist: slide the particle along its swing so its crossing
        # moves part of the way towards this tap
        self.assist_now = self.assist_strength()
        err, period = self.timing_error(direction)
        if self.assist_now > 0 and err is not None and abs(err) < ASSIST_WINDOW * period:
            self.p.shift_along_orbit(-self.assist_now * err)

        # Quality: how much of the best possible gain this tap delivered
        best = KICK * self.p.swing_speed()
        gain = self.p.tap(direction)
        q = max(-1.0, min(1.0, gain / best)) if best > 0 else 0.0
        self.recent = (self.recent + [q])[-12:]
        colour = (60, 190, 90) if q > 0.7 else (230, 180, 40) if q > 0.2 else (220, 60, 50)
        self.flash[direction] = (0.12, colour)

    def update(self, dt, audio):
        if self.done:
            self.burst += dt
            audio.update(1.0, True, dt)
            return
        for _ in range(SUBSTEPS):
            x_before = self.p.x
            self.p.step(dt / SUBSTEPS)
            if x_before * self.p.x < 0 or (x_before != 0 and self.p.x == 0):
                self.last_cross[1 if self.p.v > 0 else -1] = self.p.t
        audio.update(self.p.heat(), False, dt)
        if self.p.t - (self.tap_times[-1] if self.tap_times else -1e9) > 0.5:
            self.assist_now = 0.0
        self.best_heat = max(self.best_heat, self.p.heat())

        # Cues for the next centre crossing
        t_next, direction = self.p.next_crossing()
        half = 0.5 / self.p.frequency()
        for d in (-1, 1):
            self.cue[d] = 0.0
        if t_next is not None:
            closeness = max(0.0, 1 - t_next / (0.5 * half))
            self.cue[direction] = closeness
            crossing_at = round(self.p.t + t_next, 2)
            if t_next <= AUDIO_LEAD and self.clicked_for != crossing_at and self.p.amplitude() > 0.01:
                audio.click(direction, self.p.heat())
                self.clicked_for = crossing_at

        for d in (-1, 1):
            left, colour = self.flash[d]
            self.flash[d] = (max(0.0, left - dt), colour)

        if self.p.escaped():
            self.done = True
            self.escape_time = self.p.t


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def well_to_screen(x, e):
    """Screen point for position x and energy e (energy drawn on the heat scale)."""
    return CX + x * WELL_HALF_WIDTH, WELL_BOTTOM_Y - heat_of(e) * WELL_DEPTH


def heat_colour(h):
    h = max(0.0, min(1.0, h))
    stops = [(0.0, (60, 110, 255)), (0.5, (170, 70, 200)), (0.8, (240, 90, 40)), (1.0, (255, 210, 60))]
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if h <= b:
            f = (h - a) / (b - a)
            return tuple(int(u + (w - u) * f) for u, w in zip(ca, cb))
    return stops[-1][1]


XS = np.linspace(-1.12, 1.12, 700)
WELL_LINE = [well_to_screen(x, min(potential(x), E_ESCAPE)) for x in XS]


def draw_particle(screen, game):
    p = game.p
    h = min(p.heat(), 1.0)
    colour = heat_colour(h)
    spread = max(0.0, min(1.0, (h - 0.35) / 0.45))   # 0 = ball, 1 = fully spread packet
    amp = p.amplitude()

    # The ball rides on the well wall; the packet sits on its energy level
    # (like a textbook energy-level diagram). Blend between the two.
    bx, by = well_to_screen(p.x, potential(p.x))
    level_y = WELL_BOTTOM_Y - h * WELL_DEPTH
    cy = (1 - spread) * (by - 15) + spread * level_y
    cx = bx

    if game.done:
        # Burst: the packet spills over the rim and fades
        width = 0.3 + 2.5 * game.burst
        fade = max(0.0, 1 - game.burst / 1.5)
        xs = XS * 1.4
        env = np.exp(-0.5 * (xs / width) ** 2) * fade
        pts = [(CX + x * WELL_HALF_WIDTH, WELL_BOTTOM_Y - WELL_DEPTH - 6 - 90 * e * abs(math.cos(9 * x - 20 * game.burst)))
               for x, e in zip(xs, env)]
        pygame.draw.lines(screen, colour, False, pts, 3)
        return

    if spread <= 0:
        pygame.draw.circle(screen, colour, (int(cx), int(cy)), 15)
        return

    # Wave packet: Gaussian envelope centred on the particle, widening with heat,
    # confined between the walls at its energy level. Ripple density follows
    # the particle's speed (like a de Broglie wavelength), so the ripples crowd
    # together as it sweeps through the centre: the moment to tap.
    sigma = min((15 + 75 * spread) / WELL_HALF_WIDTH, 0.3 * amp)
    speed_frac = abs(p.v) / max(p.swing_speed(), 1e-9)
    k = 2 * math.pi * (0.5 + 3.0 * speed_frac) / (2.0 * sigma)
    inside = np.abs(XS) <= amp
    xs = XS[inside]
    if len(xs) < 3:
        return
    rel = xs - p.x
    wall_fade = np.clip((amp - np.abs(xs)) / 0.04, 0, 1)          # soft edges at the walls
    env = np.exp(-0.5 * (rel / sigma) ** 2) * wall_fade
    wave = env * np.cos(k * rel)
    amp_px = 14 + 22 * spread
    sx = CX + xs * WELL_HALF_WIDTH
    glow = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    upper = list(zip(sx, cy - amp_px * env))
    lower = list(zip(sx, cy + amp_px * env))
    pygame.draw.polygon(glow, colour + (int(40 + 100 * speed_frac),), upper + lower[::-1])
    screen.blit(glow, (0, 0))
    pygame.draw.lines(screen, colour, False, list(zip(sx, cy - amp_px * wave)), 3)
    if spread < 0.5:
        r = int(15 * (1 - 2 * spread))
        if r > 1:
            pygame.draw.circle(screen, colour, (int(cx), int(cy)), r)


def draw_pad(screen, font, centre, direction, cue, flash):
    x, y = centre
    base = 200 - int(120 * cue)
    colour = (base, base, base + int(55 * cue))
    left, fcol = flash
    if left > 0 and fcol:
        colour = fcol
    s = 34
    if direction < 0:
        pts = [(x - s, y), (x + s * 0.6, y - s), (x + s * 0.6, y + s)]
    else:
        pts = [(x + s, y), (x - s * 0.6, y - s), (x - s * 0.6, y + s)]
    pygame.draw.polygon(screen, colour, pts)
    if cue > 0:
        pygame.draw.polygon(screen, (40, 60, 200), pts, max(1, int(5 * cue)))


def draw(screen, fonts, game, audio):
    big, small = fonts
    p = game.p
    screen.fill((248, 247, 244))

    # Well and rim
    pygame.draw.lines(screen, (120, 120, 120), False, WELL_LINE, 3)
    rim_y = WELL_BOTTOM_Y - WELL_DEPTH
    pygame.draw.line(screen, (0, 0, 0), (0, rim_y), (CX - WELL_HALF_WIDTH * 1.12, rim_y), 3)
    pygame.draw.line(screen, (0, 0, 0), (CX + WELL_HALF_WIDTH * 1.12, rim_y), (WIDTH, rim_y), 3)

    # Energy level line and best so far
    for level, col, w in ((game.best_heat, (90, 170, 90), 2), (min(p.heat(), 1.0), (200, 200, 200), 1)):
        a = amplitude_for_energy(energy_of(level))
        y = WELL_BOTTOM_Y - level * WELL_DEPTH
        pygame.draw.line(screen, col, (CX - a * WELL_HALF_WIDTH, y), (CX + a * WELL_HALF_WIDTH, y), w)

    draw_particle(screen, game)

    # Pads
    pad_y = 150
    draw_pad(screen, big, (CX - 120, pad_y), -1, game.cue[-1], game.flash[-1])
    draw_pad(screen, big, (CX + 120, pad_y), 1, game.cue[1], game.flash[1])

    # Heat bar
    bx, by, bw, bh = 24, 70, 22, 360
    h = 1.0 if game.done else p.heat()
    pygame.draw.rect(screen, (225, 225, 225), (bx, by, bw, bh))
    pygame.draw.rect(screen, heat_colour(h), (bx, by + bh - int(bh * h), bw, int(bh * h)))
    best_y = by + bh - int(bh * game.best_heat)
    pygame.draw.line(screen, (90, 170, 90), (bx - 4, best_y), (bx + bw + 4, best_y), 2)
    pygame.draw.rect(screen, (70, 70, 70), (bx, by, bw, bh), 1)
    screen.blit(small.render("heat", True, (60, 60, 60)), (bx - 2, by + bh + 6))

    # Readouts
    taps = 2 * p.frequency()
    acc = (sum(game.recent) / len(game.recent)) if game.recent else 0.0
    window = 1000 * 0.25 / p.frequency()
    text = (f"time {p.t:5.1f} s     tempo {taps:4.1f} taps/s     "
            f"window +-{window:3.0f} ms     timing {acc*100:4.0f}%")
    screen.blit(small.render(text, True, (40, 40, 40)), (70, 16))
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
    screen.blit(small.render("     ".join(notes), True, (120, 120, 120)), (70, 40))

    if game.done:
        msg = big.render(f"Escaped in {game.escape_time:.1f} s!   R to play again", True, (20, 20, 20))
        screen.blit(msg, (CX - msg.get_width() // 2, 220))
    elif p.t < 8:
        hint = small.render("Tap the lit arrow as the particle sweeps through the centre.",
                            True, (110, 110, 110))
        screen.blit(hint, (CX - hint.get_width() // 2, 210))


def main():
    pygame.mixer.pre_init(44100, -16, 2, 256)
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Resonance Escape")
    clock = pygame.time.Clock()
    fonts = (pygame.font.SysFont(None, 38), pygame.font.SysFont(None, 24))
    audio = Audio()
    game = Game()

    left_keys = {pygame.K_LEFT, pygame.K_a}
    right_keys = {pygame.K_RIGHT, pygame.K_d}

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    game.reset()
                elif event.key == pygame.K_c:
                    audio.clicks_on = not audio.clicks_on
                elif event.key == pygame.K_k:
                    audio.kettle_on = not audio.kettle_on
                elif event.key in left_keys:
                    game.handle_tap(-1, audio)
                elif event.key in right_keys:
                    game.handle_tap(1, audio)

        game.update(1.0 / FPS, audio)
        draw(screen, fonts, game, audio)
        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()