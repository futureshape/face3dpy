"""A minimal moderngl + pyglet renderer to display frames as a texture.

This is a proof-of-concept: it creates a pyglet window and a moderngl
context, updates a texture each frame from numpy arrays, and renders
that texture to a fullscreen quad. It runs the pyglet event loop in the
main thread (pyglet requires this on macOS). Camera capture should run
in a background thread and call `set_frame(frame)`.
"""
import threading
import numpy as np
import pyglet
import moderngl
import traceback
import sys


VERTEX_SHADER = """
#version 330
in vec2 in_pos;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

FRAGMENT_SHADER = """
#version 330
uniform sampler2D Texture;
in vec2 v_uv;
out vec4 f_color;
void main() {
    f_color = texture(Texture, v_uv);
}
"""


class GLRenderer:
    def __init__(self, width=640, height=480, title='face3dpy-gl'):
        self.width = width
        self.height = height
        self.title = title
        self._frame = None
        self._lock = threading.Lock()
        self.window = None
        self.ctx = None
        self.prog = None
        self.tex = None
        self.vao = None

    def set_frame(self, frame):
        # frame: BGR uint8 numpy HxWx3
        with self._lock:
            self._frame = frame.copy()

    def _init_gl(self):
        # create moderngl context from pyglet
        try:
            self.ctx = moderngl.create_context()
            self.prog = self.ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=FRAGMENT_SHADER)
        except Exception:
            print('gl_renderer: _init_gl failed', file=sys.stderr)
            traceback.print_exc()
            raise

        # fullscreen quad (pos, uv)
        vertices = np.array([
            -1.0, -1.0, 0.0, 0.0,
             1.0, -1.0, 1.0, 0.0,
            -1.0,  1.0, 0.0, 1.0,
             1.0,  1.0, 1.0, 1.0,
        ], dtype='f4')
        vbo = self.ctx.buffer(vertices.tobytes())
        self.vao = self.ctx.simple_vertex_array(self.prog, vbo, 'in_pos', 'in_uv')

        # initial texture
        self.tex = self.ctx.texture((self.width, self.height), 3)
        self.tex.repeat_x = False
        self.tex.repeat_y = False

    def _on_draw(self):
        self.window.clear()
        frame = None
        with self._lock:
            if self._frame is not None:
                frame = self._frame
        if frame is not None:
            # convert BGR->RGB and flip vertically for GL
            img = frame[:, :, ::-1]
            img = np.ascontiguousarray(np.flipud(img))
            h, w = img.shape[:2]
            if (w, h) != (self.width, self.height):
                # resize texture to new size
                self.width, self.height = w, h
                self.tex.release()
                self.tex = self.ctx.texture((self.width, self.height), 3)
            self.tex.write(img.tobytes())
            self.tex.use(location=0)
            self.vao.render(moderngl.TRIANGLE_STRIP)

    def run(self):
        # create window and start pyglet app (must be called from main thread)
        print('gl_renderer: starting run()', file=sys.stderr)
        try:
            # quick platform/display check
            try:
                display = pyglet.canvas.get_display()
                screen = pyglet.canvas.get_display().get_default_screen()
                print(f'gl_renderer: display={display}, screen={screen.width}x{screen.height}', file=sys.stderr)
            except Exception as e:
                print('gl_renderer: failed to query pyglet display', e, file=sys.stderr)

            config = pyglet.gl.Config(double_buffer=True)
            print('gl_renderer: creating window', file=sys.stderr)
            self.window = pyglet.window.Window(width=self.width, height=self.height, caption=self.title, config=config)
            print('gl_renderer: window created', file=sys.stderr)

            @self.window.event
            def on_draw():
                self._on_draw()

            self._init_gl()

            print('gl_renderer: entering pyglet.app.run()', file=sys.stderr)
            pyglet.app.run()
            print('gl_renderer: pyglet.app.run() returned', file=sys.stderr)
        except Exception:
            print('gl_renderer: run() failed', file=sys.stderr)
            traceback.print_exc()
            raise
