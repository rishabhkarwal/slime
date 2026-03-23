from sys import exit
from math import sin, cos, pi
from random import uniform
import pygame
pygame.init()

clock = pygame.time.Clock()
fps = 60

WIDTH, HEIGHT = 300, 300
screen = pygame.display.set_mode([WIDTH, HEIGHT], pygame.NOFRAME)

background = (40, 44, 52)
accent = (255, 251, 237)

font = pygame.font.SysFont("consolas", 25)

class Agent:
    speed = 2
    def __init__(self, position, angle):
        self.x, self.y = position
        self.angle = angle

    def move(self):
        dx, dy = cos(self.angle), sin(self.angle)

        self.x += dx * self.speed
        self.y += dy * self.speed

        if self.x < 0 or self.x >= WIDTH or self.y < 0 or self.y >= HEIGHT:
            self.x = min(WIDTH - 1, max(0, self.x))
            self.y = min(HEIGHT - 1, max(0, self.y))
            self.angle = uniform(0, pi * 2)

    def trail(self, environment):
        environment.deposit(self.x, self.y, 0.5)

    def draw(self):
        pygame.draw.circle(screen, accent, (int(self.x), int(self.y)), 1)

class Environment:
    def __init__(self, width, height):
        self.width = width
        self.height = height

        self.grid = [[0.0 for _ in range(height)] for _ in range(width)]

        self.decay_rate = 0.9
        self.trail_surface = pygame.Surface((width, height), pygame.SRCALPHA)

    def deposit(self, x, y, amount):
        _x, _y = int(x), int(y)
        self.grid[_x][_y] = min(1.0, self.grid[_x][_y] + amount)

    def diffuse_and_decay(self):
        # Create a temporary grid to hold the blurred values
        _grid = [[0.0 for _ in range(self.height)] for _ in range(self.width)]
        
        for x in range(self.width):
            for y in range(self.height):
                value = 0.0
                
                for dx in range(-1, 2):
                    for dy in range(-1, 2):
                        _x = x + dx
                        _y = y + dy
                        
                        if 0 <= _x < self.width and 0 <= _y < self.height:
                            value += self.grid[_x][_y]

                blur = value / 9.0
                
                blur = blur * self.decay_rate

                if blur < 0.01:
                    blur = 0.0

                _grid[x][y] = blur

        self.grid = _grid

    def draw(self):
        self.trail_surface.fill((0, 0, 0, 0))

        for x in range(self.width):
            for y in range(self.height):
                value = self.grid[x][y]
                if value > 0:
                    alpha = int(value * 255)
                    colour = (accent[0], accent[1], accent[2], alpha)
                    self.trail_surface.set_at((x, y), colour)

        screen.blit(self.trail_surface, (0, 0))

def main():
    N = 100
    environment = Environment(WIDTH, HEIGHT)
    agents = [Agent((uniform(0, WIDTH), uniform(0, HEIGHT)), uniform(0, pi * 2)) for _ in range(N)]
    while 1:
        for event in pygame.event.get():
            if (event.type == pygame.QUIT) or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                pygame.quit(); exit()

        screen.fill(background)

        environment.diffuse_and_decay()
        environment.draw()

        for agent in agents:
            agent.move()
            agent.trail(environment)
            agent.draw()

        screen.blit(font.render(f"FPS: {clock.get_fps() :.0f}", True, accent), (10, 10))

        pygame.display.update()

        clock.tick(fps)

if __name__ == '__main__':
    main()