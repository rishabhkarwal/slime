from sys import exit
from math import sin, cos, pi
from random import uniform
import pygame
pygame.init()

clock = pygame.time.Clock()
fps = 60

WIDTH, HEIGHT = 500, 500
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
        dx, dy = sin(self.angle), cos(self.angle)

        self.x += dx * self.speed
        self.y += dy * self.speed

        # boundary check: if agent hits a wall; pick a new random direction
        if self.x < 0 or self.x >= WIDTH or self.y < 0 or self.y >= HEIGHT:
            self.x = min(WIDTH - 1, max(0, self.x))
            self.y = min(HEIGHT - 1, max(0, self.y))
            self.angle = uniform(0, pi * 2)

    def draw(self):
        pygame.draw.circle(screen, accent, (int(self.x), int(self.y)), 1)

def main():
    N = 500
    agents = [Agent((uniform(0, WIDTH), uniform(0, HEIGHT)), uniform(0, pi * 2)) for _ in range(N)]
    while 1:
        for event in pygame.event.get():
            if (event.type == pygame.QUIT) or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                pygame.quit(); exit()

        screen.fill(background)

        for agent in agents:
            agent.move()
            agent.draw()

        screen.blit(font.render(f"FPS: {clock.get_fps() :.0f}", True, accent), (10, 10))

        pygame.display.update()

        clock.tick(fps)

if __name__ == '__main__':
    main()