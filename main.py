from sys import exit
import numpy as np
from scipy.ndimage import convolve
import pygame
pygame.init()

clock = pygame.time.Clock()
fps = 60

WIDTH, HEIGHT = 300, 300
screen = pygame.display.set_mode([WIDTH, HEIGHT], pygame.NOFRAME)

background = (0, 0, 15)
accent = (255, 251, 237)
mid_colour = (10, 20, 180)
peak_colour = (0, 220, 255)

font = pygame.font.SysFont("consolas", 25)

N = 10000
speed = 1.5
turn_speed = 0.4
sensor_angle = np.pi / 4
sensor_distance = 9.0
decay_rate = 0.95

angles_init = np.random.uniform(0, np.pi * 2, N)
radii = np.random.uniform(0, min(HEIGHT, WIDTH) * 0.2, N)
agents_x = WIDTH  / 2 + np.cos(angles_init) * radii
agents_y = HEIGHT / 2 + np.sin(angles_init) * radii
agents_angle = angles_init

trail_map = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
display_array = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
blur_kernel = np.ones((3, 3), dtype=np.float32) / 9.0

def sense(x_coords, y_coords, angles, angle_offset, grid):
    sensor_angle_offset = angles + angle_offset

    dx, dy = np.cos(sensor_angle_offset), np.sin(sensor_angle_offset)

    sensor_x = x_coords + dx * sensor_distance
    sensor_y = y_coords + dy * sensor_distance

    _x, _y = sensor_x.astype(int), sensor_y.astype(int)

    valid_mask = (_x >= 0) & (_x < WIDTH) & (_y >= 0) & (_y < HEIGHT)

    readings = np.zeros(N, dtype=np.float32)
    readings[valid_mask] = grid[_y[valid_mask], _x[valid_mask]]

    return readings

def main():
    global agents_x, agents_y, agents_angle, trail_map
    bg = np.array(background, dtype=np.float32)
    mid = np.array(mid_colour, dtype=np.float32)
    peak = np.array(peak_colour, dtype=np.float32)

    while 1:
        for event in pygame.event.get():
            if (event.type == pygame.QUIT) or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                pygame.quit(); exit()

        _forward = sense(agents_x, agents_y, agents_angle, 0.0, trail_map)
        _left = sense(agents_x, agents_y, agents_angle, sensor_angle, trail_map)
        _right = sense(agents_x, agents_y, agents_angle, -sensor_angle, trail_map)
        
        random_steer = np.random.uniform(0, 1, N)
        
        stay_forward = (_forward > _left) & (_forward > _right)
        turn_random = (_forward < _left) & (_forward < _right)
        turn_right = (_right > _left) & ~stay_forward & ~turn_random
        turn_left = (_left > _right) & ~stay_forward & ~turn_random
        
        agents_angle[turn_random] += (random_steer[turn_random] - 0.5) * 2 * turn_speed
        agents_angle[turn_right] -= random_steer[turn_right] * turn_speed
        agents_angle[turn_left] += random_steer[turn_left] * turn_speed

        dx, dy = np.cos(agents_angle), np.sin(agents_angle)

        agents_x += dx * speed
        agents_y += dy * speed

        out_of_bounds = (agents_x < 0) | (agents_x >= WIDTH) | (agents_y < 0) | (agents_y >= HEIGHT)

        agents_x = np.clip(agents_x, 0, WIDTH  - 1.001)
        agents_y = np.clip(agents_y, 0, HEIGHT - 1.001)
        agents_angle[out_of_bounds] = np.random.uniform(0, np.pi * 2, np.sum(out_of_bounds))

        _x,_y = agents_x.astype(int), agents_y.astype(int)

        np.add.at(trail_map, (_y, _x), 1.0)
        np.clip(trail_map, 0.0, 1.0, out=trail_map)

        trail_map = convolve(trail_map, blur_kernel, mode='constant', cval=0.0)

        np.clip(trail_map, 0.0, 1.0, out=trail_map)

        trail_map *= decay_rate
        trail_map[trail_map < 0.01] = 0.0

        t = trail_map[..., np.newaxis]
        low    = bg  + (mid  - bg)  * np.minimum(t * 2, 1.0)
        high   = mid + (peak - mid) * np.clip((t - 0.5) * 2, 0.0, 1.0)

        blended = np.where(t < 0.5, low, high)

        display_array[:] = np.clip(blended, 0, 255).astype(np.uint8)

        pygame.surfarray.blit_array(screen, display_array.transpose(1, 0, 2))

        screen.blit(font.render(f"FPS: {clock.get_fps() :.0f}", True, accent), (10, 10))

        pygame.display.update()

        clock.tick(fps)

if __name__ == '__main__':
    main()