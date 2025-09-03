"""SDL/pygame renderer for fullscreen or windowed output.

This renderer uses pygame to create a window or use the framebuffer SDL driver
if configured. It exposes `set_frame(frame)` and `run()` similar to the GL
renderer. It's a simpler, portable approach that should work on RPi with
SDL framebuffer drivers.
"""
import threading
import numpy as np
import pygame


class SDLRenderer:
    def __init__(self, width=640, height=480, title='face3dpy-sdl', fullscreen=False):
        self.width = width
        self.height = height
        self.title = title
        self.fullscreen = fullscreen
        self._frame = None
        self._lock = threading.Lock()
        self.running = False

    def set_frame(self, frame):
        with self._lock:
            self._frame = frame.copy()

    def run(self):
        pygame.init()
        flags = 0
        if self.fullscreen:
            flags |= pygame.FULLSCREEN
        screen = pygame.display.set_mode((self.width, self.height), flags)
        pygame.display.set_caption(self.title)
        clock = pygame.time.Clock()
        self.running = True
        try:
            while self.running:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self.running = False

                frame = None
                with self._lock:
                    if self._frame is not None:
                        frame = self._frame

                if frame is not None:
                    # convert BGR to RGB
                    img = frame[:, :, ::-1]
                    surf = pygame.image.frombuffer(img.tobytes(), (img.shape[1], img.shape[0]), 'RGB')
                    if (img.shape[1], img.shape[0]) != (self.width, self.height):
                        surf = pygame.transform.scale(surf, (self.width, self.height))
                    screen.blit(surf, (0, 0))
                    pygame.display.flip()

                clock.tick(30)
        finally:
            pygame.quit()
