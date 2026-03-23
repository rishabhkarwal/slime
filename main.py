from sys import exit
import numpy as np
from numba import njit, prange
import pygame
pygame.init()

clock = pygame.time.Clock()
fps = 60

WIDTH, HEIGHT = 1400, 700
screen = pygame.display.set_mode([WIDTH, HEIGHT], pygame.NOFRAME)

background = (0, 0, 15)
accent = (255, 251, 237)
mid_colour = (10, 20, 180)
peak_colour = (0, 220, 255)

font = pygame.font.SysFont("consolas", 25)

N = 100000
speed = 2
turn_speed = 1.2
sensor_angle = np.pi / 8
sensor_distance = 10
decay_rate = 0.99

angles_init = np.random.uniform(0, np.pi * 2, N)
radii = np.random.uniform(0, min(HEIGHT, WIDTH) * 0.2, N)
agents_x = WIDTH  / 2 + np.cos(angles_init) * radii
agents_y = HEIGHT / 2 + np.sin(angles_init) * radii
agents_angle = angles_init

trail_map = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
trail_map_next = np.zeros((HEIGHT, WIDTH), dtype=np.float32)

display_array = np.zeros((WIDTH, HEIGHT, 3), dtype=np.uint8)

bg_arr = np.array(background, dtype=np.float32)
mid_arr = np.array(mid_colour, dtype=np.float32)
peak_arr = np.array(peak_colour, dtype=np.float32)


@njit(parallel=True, fastmath=True)
def update_agents(x_arr, y_arr, angle_arr, grid, width, height, sens_dist, sens_angle, t_speed, m_speed):
    for i in prange(len(x_arr)):
        x = x_arr[i]
        y = y_arr[i]
        angle = angle_arr[i]

        # sense
        weight_forward = 0.0
        weight_left = 0.0
        weight_right = 0.0

        ## forward sensor
        fx = int(x + np.cos(angle) * sens_dist)
        fy = int(y + np.sin(angle) * sens_dist)
        if 0 <= fx < width and 0 <= fy < height:
            weight_forward = grid[fy, fx]

        ## left sensor
        lx = int(x + np.cos(angle + sens_angle) * sens_dist)
        ly = int(y + np.sin(angle + sens_angle) * sens_dist)
        if 0 <= lx < width and 0 <= ly < height:
            weight_left = grid[ly, lx]

        ## right sensor
        rx = int(x + np.cos(angle - sens_angle) * sens_dist)
        ry = int(y + np.sin(angle - sens_angle) * sens_dist)
        if 0 <= rx < width and 0 <= ry < height:
            weight_right = grid[ry, rx]

        # steer
        random_steer = np.random.uniform(0.0, 1.0)
        if weight_forward > weight_left and weight_forward > weight_right:
            pass
        elif weight_forward < weight_left and weight_forward < weight_right:
            angle += (random_steer - 0.5) * 2.0 * t_speed
        elif weight_right > weight_left:
            angle -= random_steer * t_speed
        elif weight_left > weight_right:
            angle += random_steer * t_speed

        # move
        x += np.cos(angle) * m_speed
        y += np.sin(angle) * m_speed

        # boundary check
        if x < 0 or x >= width or y < 0 or y >= height:
            x = min(width - 1.001, max(0.0, x))
            y = min(height - 1.001, max(0.0, y))
            angle = np.random.uniform(0.0, 2.0 * np.pi)

        # update arrays
        x_arr[i] = x
        y_arr[i] = y
        angle_arr[i] = angle

        # deposit
        ix = int(x)
        iy = int(y)
        grid[iy, ix] = min(1.0, grid[iy, ix] + 1.0)


@njit(parallel=True, fastmath=True)
def diffuse_and_decay(grid, new_grid, decay):
    h, w = grid.shape

    for y in prange(1, h - 1):
        for x in range(1, w - 1):
            total = (
                grid[y-1, x-1] + grid[y-1, x] + grid[y-1, x+1] +
                grid[y,   x-1] + grid[y,   x] + grid[y,   x+1] +
                grid[y+1, x-1] + grid[y+1, x] + grid[y+1, x+1]
            )
            val = (total / 9.0) * decay
            
            if val < 0.01:
                val = 0.0
                
            new_grid[y, x] = val


@njit(parallel=True, fastmath=True)
def render_colours(grid, display, bg, mid, peak):
    h, w = grid.shape
    for y in prange(h):
        for x in range(w):
            t = grid[y, x]
            if t < 0.5:
                factor = min(t * 2.0, 1.0)
                r = bg[0] + (mid[0] - bg[0]) * factor
                g = bg[1] + (mid[1] - bg[1]) * factor
                b = bg[2] + (mid[2] - bg[2]) * factor
            else:
                factor = min((t - 0.5) * 2.0, 1.0)
                r = mid[0] + (peak[0] - mid[0]) * factor
                g = mid[1] + (peak[1] - mid[1]) * factor
                b = mid[2] + (peak[2] - mid[2]) * factor
            
            display[x, y, 0] = min(max(int(r), 0), 255)
            display[x, y, 1] = min(max(int(g), 0), 255)
            display[x, y, 2] = min(max(int(b), 0), 255)


def main():
    global agents_x, agents_y, agents_angle, trail_map, trail_map_next
    
    while 1:
        for event in pygame.event.get():
            if (event.type == pygame.QUIT) or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                pygame.quit(); exit()

        update_agents(
            agents_x, agents_y, agents_angle, trail_map, 
            WIDTH, HEIGHT, sensor_distance, sensor_angle, turn_speed, speed
        )

        trail_map_next.fill(0.0)

        diffuse_and_decay(trail_map, trail_map_next, decay_rate)

        trail_map, trail_map_next = trail_map_next, trail_map

        render_colours(trail_map, display_array, bg_arr, mid_arr, peak_arr)

        pygame.surfarray.blit_array(screen, display_array)

        screen.blit(font.render(f"FPS: {clock.get_fps() :.0f}", True, accent), (10, 10))
        pygame.display.update()
        clock.tick(fps)

if __name__ == '__main__':
    main()