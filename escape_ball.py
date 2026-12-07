"""
Thermal Escape - pump a ball out of a potential well by resonant jiggling.

Controls
    Left / Right arrows : push the ball sideways (hold to keep pushing)
    R                   : restart
    Esc                 : quit

How it works
    The curve is the potential energy V(x) of a particle, and the ball is drawn
    sitting on it, so it can never leave the wall. The only state is a horizontal
    position x and velocity v. Each step the acceleration is

        restoring force -dV/dx (steeper wall = stronger pull back)
      + your push (left or right)
      - linear friction (proportional to speed)

    Pushing in the direction the ball is already moving adds energy; pushing
    against it removes energy. Friction removes more energy the faster the ball
    goes, so you only climb if your pushes stay in time with the swing.

    The well is a parabola with an optional quartic term (STIFFEN). With
    STIFFEN = 0 it is a perfect harmonic well and the swing tempo never
    changes, however big the swing. With STIFFEN > 0 the walls steepen faster
    than a parabola near the rim, so the swing tempo speeds up as the ball gets
    "hotter" and you have to jiggle faster to stay in sync.
"""

import math
import sys

import pygame

# --- Screen ---
WIDTH, HEIGHT = 800, 600
FPS = 60
SUBSTEPS = 8                 # physics steps per frame (keeps integration smooth)

# --- Well shape (pixels) ---
HALF_WIDTH = 280             # horizontal distance from centre to rim
DEPTH = 380                  # height of rim above the bottom of the pit
STIFFEN = 0.6                # 0 = pure parabola; up to 1 = mostly quartic walls
BOTTOM_Y = HEIGHT - 50       # screen y of the bottom of the pit
CX = WIDTH // 2              # screen x of the centre of the pit

# --- Physics (pixels and seconds) ---
GRAVITY = 1400.0             # px/s^2
PUSH = 0.12 * GRAVITY        # horizontal push from an arrow key, px/s^2
FRICTION = 0.11              # linear damping rate, 1/s
BALL_RADIUS = 15


# ---------------------------------------------------------------------------
# Well geometry: height above the bottom as a function of horizontal offset x
# ---------------------------------------------------------------------------
def height(x):
    u = x / HALF_WIDTH
    return DEPTH * ((1 - STIFFEN) * u**2 + STIFFEN * u**4)


def slope(x):
    u = x / HALF_WIDTH
    return DEPTH / HALF_WIDTH * (2 * (1 - STIFFEN) * u + 4 * STIFFEN * u**3)


# ---------------------------------------------------------------------------
# Physics
# ---------------------------------------------------------------------------
def step_on_curve(x, v, drive, dt):
    """Advance the particle by dt. drive is -1, 0 or +1.

    The curve is the potential energy landscape V(x) = GRAVITY * height(x),
    so the restoring force is -dV/dx and the particle moves horizontally while
    being drawn on the curve. v is the horizontal velocity.
    Semi-implicit Euler: update velocity first, then position.
    """
    accel = -GRAVITY * slope(x) + PUSH * drive - FRICTION * v
    v += accel * dt
    x += v * dt
    return x, v


def energy_fraction(x, v):
    """Kinetic + potential energy as a fraction of what is needed to reach the rim."""
    return (0.5 * v * v + GRAVITY * height(x)) / (GRAVITY * DEPTH)


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def to_screen(x, h):
    return CX + x, BOTTOM_Y - h


def ball_centre_on_curve(x):
    """Ball sits on top of the curve: offset from the contact point along the normal."""
    s = slope(x)
    n = math.sqrt(1 + s * s)
    px, py = to_screen(x, height(x))
    return px - BALL_RADIUS * s / n, py - BALL_RADIUS / n


def heat_colour(frac):
    frac = max(0.0, min(1.0, frac))
    cold = (50, 100, 255)
    hot = (240, 60, 30)
    return tuple(int(c + (h - c) * frac) for c, h in zip(cold, hot))


def build_well_points():
    pts = [(0, BOTTOM_Y - DEPTH)]
    for i in range(-HALF_WIDTH, HALF_WIDTH + 1, 4):
        pts.append(to_screen(i, height(i)))
    pts.append((WIDTH, BOTTOM_Y - DEPTH))
    return pts


# ---------------------------------------------------------------------------
# Game
# ---------------------------------------------------------------------------
class Game:
    def __init__(self):
        self.reset()

    def reset(self):
        self.x = 0.0
        self.v = 0.0
        self.time = 0.0
        self.escaped = False
        self.escape_time = None
        self.flight = None            # (sx, sy, vx, vy) in screen coords once escaped
        self.best = 0.0
        self.last_turn_time = None
        self.half_periods = []        # recent times between turning points
        self.prev_v = 0.0

    def update(self, drive, frame_dt):
        if self.escaped:
            sx, sy, vx, vy = self.flight
            vy += GRAVITY * frame_dt
            sx += vx * frame_dt
            sy += vy * frame_dt
            ground = BOTTOM_Y - DEPTH - BALL_RADIUS
            if sy > ground and (sx < CX - HALF_WIDTH or sx > CX + HALF_WIDTH):
                sy = ground
                vy = -0.4 * vy if abs(vy) > 60 else 0.0
                vx *= 0.99
            self.flight = (sx, sy, vx, vy)
            return

        dt = frame_dt / SUBSTEPS
        for _ in range(SUBSTEPS):
            self.x, self.v = step_on_curve(self.x, self.v, drive, dt)
            self.time += dt

            # Record turning points to show the current swing tempo
            if self.prev_v * self.v < 0:
                if self.last_turn_time is not None:
                    self.half_periods.append(self.time - self.last_turn_time)
                    self.half_periods = self.half_periods[-4:]
                self.last_turn_time = self.time
            self.prev_v = self.v

            if abs(self.x) >= HALF_WIDTH:
                self.launch()
                return

        self.best = max(self.best, height(self.x) / DEPTH)

    def launch(self):
        """Ball crossed the rim: switch to free flight with its current velocity."""
        self.escaped = True
        self.escape_time = self.time
        self.best = 1.0
        vx = self.v
        vy_up = min(abs(self.v * slope(self.x)), 900.0)   # follow the wall, capped
        sx, sy = ball_centre_on_curve(self.x)
        self.flight = (sx, sy, vx, -vy_up)

    def ball_position(self):
        if self.escaped:
            return self.flight[0], self.flight[1]
        return ball_centre_on_curve(self.x)

    def swing_period(self):
        if len(self.half_periods) < 2:
            return None
        return 2 * sum(self.half_periods) / len(self.half_periods)


def draw(screen, font, small, game, well_pts, drive):
    screen.fill((250, 250, 248))

    # Ground and well
    pygame.draw.lines(screen, (120, 120, 120), False, well_pts, 3)
    rim_y = BOTTOM_Y - DEPTH
    pygame.draw.line(screen, (230, 80, 80), (CX - HALF_WIDTH, rim_y),
                     (CX + HALF_WIDTH, rim_y), 1)

    # Height markers on the wall at 25 %, 50 %, 75 %
    for frac in (0.25, 0.5, 0.75):
        y = BOTTOM_Y - frac * DEPTH
        pygame.draw.line(screen, (225, 225, 225), (CX - HALF_WIDTH, y),
                         (CX + HALF_WIDTH, y), 1)

    # Best height reached
    best_y = BOTTOM_Y - game.best * DEPTH
    pygame.draw.line(screen, (90, 170, 90), (CX - HALF_WIDTH, best_y),
                     (CX + HALF_WIDTH, best_y), 2)

    # Ball
    e = 1.0 if game.escaped else energy_fraction(game.x, game.v)
    bx, by = game.ball_position()
    pygame.draw.circle(screen, heat_colour(e), (int(bx), int(by)), BALL_RADIUS)

    # Heat bar
    bar_x, bar_y, bar_w, bar_h = 20, 60, 20, 300
    pygame.draw.rect(screen, (220, 220, 220), (bar_x, bar_y, bar_w, bar_h))
    fill = int(bar_h * min(e, 1.0))
    pygame.draw.rect(screen, heat_colour(e),
                     (bar_x, bar_y + bar_h - fill, bar_w, fill))
    pygame.draw.rect(screen, (80, 80, 80), (bar_x, bar_y, bar_w, bar_h), 1)
    screen.blit(small.render("heat", True, (60, 60, 60)), (bar_x - 4, bar_y + bar_h + 6))

    # Drive indicator
    arrow_col = (40, 40, 40)
    if drive < 0:
        pygame.draw.polygon(screen, arrow_col, [(CX - 40, 40), (CX - 20, 30), (CX - 20, 50)])
    elif drive > 0:
        pygame.draw.polygon(screen, arrow_col, [(CX + 40, 40), (CX + 20, 30), (CX + 20, 50)])

    # Text
    period = game.swing_period()
    tempo = f"swing period {period:.2f} s" if period else "swing period  -"
    info = f"time {game.time:5.1f} s    best {game.best*100:3.0f}%    {tempo}"
    screen.blit(small.render(info, True, (40, 40, 40)), (60, 12))

    if game.escaped:
        msg = font.render(f"Escaped in {game.escape_time:.1f} s!  Press R to play again",
                          True, (20, 20, 20))
        screen.blit(msg, (WIDTH // 2 - msg.get_width() // 2, 90))
    elif game.time < 6:
        hint = small.render("Push in the direction the ball is moving. Switch as it turns.",
                            True, (100, 100, 100))
        screen.blit(hint, (WIDTH // 2 - hint.get_width() // 2, 90))


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Thermal Escape")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 34)
    small = pygame.font.SysFont(None, 24)

    well_pts = build_well_points()
    game = Game()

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

        keys = pygame.key.get_pressed()
        drive = (1 if keys[pygame.K_RIGHT] else 0) - (1 if keys[pygame.K_LEFT] else 0)

        # Fixed physics timestep so the game behaves the same on any machine
        game.update(drive, 1.0 / FPS)
        draw(screen, font, small, game, well_pts, drive)

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()