import pygame
import sys
import math

# --- Setup ---
pygame.init()
WIDTH, HEIGHT = 600, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Thermal Escape Simulation")
clock = pygame.time.Clock()

# --- Parameters ---
g = 1        # gravitational acceleration (pixels/s^2)
k = 1          # strength of quadratic potential (spring constant-like)
nu = 0.001          # Damping coefficient
kick = 5     # velocity change per key press
dt = 1      # timestep
ball_radius = 15

# Ball state
x = WIDTH // 2
y = HEIGHT - 100
vx = 0.0
vy = 0.0

# Well parameters
well_height = HEIGHT - 50   # bottom of pit (y=well_height)
escape_height = 100         # must rise above this y to escape

font = pygame.font.SysFont(None, 32)

running = True
escaped = False
drive = 0

# --- Main loop ---
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    keys = pygame.key.get_pressed()
    if keys[pygame.K_LEFT]:
        drive = - kick * dt
    elif keys[pygame.K_RIGHT]:
        drive = kick * dt
    else:
        drive = 0

    # Apply gravity
    vy += g * dt

    # Apply quadratic restoring force in x (like walls of the well), overdamped
    force_x = -k * (x - WIDTH/2) - vx * nu + drive
    ax = force_x
    vx += ax * dt

    # Bounce off sides of well
    if y - ball_radius < k*(WIDTH/2 - x)**2:
        y = k*(WIDTH/2 - x)**2
        slope_angle = math.atan(2*k*(WIDTH/2-x))
        velocity_angle = math.atan(vy/vx)
        total_velocity = math.sqrt(vx**2 + vy**2)
        exit_angle = 2*slope_angle + math.pi - velocity_angle
        # ball direction is arctan(vy/vx)
        vx = total_velocity * math.cos(exit_angle)
        vy = total_velocity * math.sin(exit_angle)

    # Update position
    x += vx * dt
    y += vy * dt

    # Bounce off bottom
    if y + ball_radius > well_height:
        y = well_height - ball_radius
        vy *= -0.8  # lose some energy on bounce

    # Bounce off side walls (keep inside screen)
    if x - ball_radius < 0:
        x = ball_radius
        vx *= -0.7
    if x + ball_radius > WIDTH:
        x = WIDTH - ball_radius
        vx *= -0.7

    # Escape check
    if y < escape_height:
        escaped = True

    # if y < k*x**2:
    #     y = k*x**2 + ball_radius
    #     y = -HEIGHT

    # --- Drawing ---
    screen.fill((255, 255, 255))

    # Draw potential well as a parabola
    for dx in range(-WIDTH//2, WIDTH//2, 5):
        px = WIDTH//2 + dx
        py = well_height - 0.002 * k * (dx**2)
        pygame.draw.circle(screen, (200, 200, 200), (px, int(py)), 2)

    # Draw escape line
    pygame.draw.line(screen, (255, 0, 0), (0, escape_height), (WIDTH, escape_height), 2)

    # Draw ball
    pygame.draw.circle(screen, (50, 100, 255), (int(x), int(y)), ball_radius)

    if escaped:
        text = font.render("Escaped!", True, (0, 0, 0))
        screen.blit(text, (WIDTH//2 - text.get_width()//2, 50))

    debug_text = f"x={x:.1f}, y={y:.1f}, vx={vx:.1f}, vy={vy:.1f}"
    debug_surface = font.render(debug_text, True, (0, 0, 0))
    screen.blit(debug_surface, (10, 10))

    pygame.display.flip()
    clock.tick(60)

pygame.quit()
sys.exit()
