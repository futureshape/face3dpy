#!/usr/bin/env python3
"""Simple framebuffer test for face3dpy.fb_display.

Usage:
  python3 fb_test.py            # Fills screen with solid blue then a gradient
  sudo python3 fb_test.py       # If permissions required for /dev/fb0

What it does:
  1. Imports face3dpy.fb_display and prints its file path.
  2. Reads framebuffer info (size + bpp) and prints it.
  3. Writes a solid blue frame.
  4. Writes a horizontal gradient (blue->red) so you can visually confirm updates.
  5. Optionally (with --loop) cycles colors every second.

Exit codes:
  0 success, 1 failure / unsupported.
"""
from __future__ import annotations
import argparse
import sys
import time
import importlib
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--loop', action='store_true', help='Continuously cycle colors after initial test')
    args = ap.parse_args()

    try:
        fb_mod = importlib.import_module('face3dpy.fb_display')
    except Exception as e:
        print(f'[fb_test] Failed to import face3dpy.fb_display: {e}', file=sys.stderr)
        return 1

    print(f"[fb_test] Using fb_display module file: {getattr(fb_mod, '__file__', 'unknown')}")

    info = fb_mod.get_fb_info()
    if info is None:
        print('[fb_test] get_fb_info() returned None (no /sys/class/graphics/fb0?)', file=sys.stderr)
        return 1
    w, h, bpp = info
    print(f'[fb_test] Framebuffer: {w}x{h} bpp={bpp}')

    # Create solid blue (BGR: (255,0,0))
    blue = np.zeros((h, w, 3), dtype=np.uint8)
    blue[..., 0] = 255  # B channel
    ok = fb_mod.show_frame_fb(blue)
    print(f'[fb_test] Write solid blue: ok={ok}')
    if not ok:
        print('[fb_test] First write failed; aborting.', file=sys.stderr)
        return 1

    time.sleep(0.5)

    # Horizontal gradient blue->red
    grad = np.zeros((h, w, 3), dtype=np.uint8)
    ramp = np.linspace(0, 255, w, dtype=np.uint8)
    grad[..., 0] = 255 - ramp  # blue decreases
    grad[..., 2] = ramp        # red increases
    ok2 = fb_mod.show_frame_fb(grad)
    print(f'[fb_test] Write gradient: ok={ok2}')
    if not ok2:
        return 1

    if not args.loop:
        return 0

    print('[fb_test] Entering color cycle loop (Ctrl+C to exit)')
    colors = [
        ('red',   (0, 0, 255)),
        ('green', (0, 255, 0)),
        ('blue',  (255, 0, 0)),
        ('white', (255, 255, 255)),
        ('black', (0, 0, 0)),
    ]
    idx = 0
    try:
        while True:
            name, (b, g, r) = colors[idx % len(colors)]
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            frame[..., 0] = b
            frame[..., 1] = g
            frame[..., 2] = r
            fb_mod.show_frame_fb(frame)
            print(f'[fb_test] color={name}')
            time.sleep(1)
            idx += 1
    except KeyboardInterrupt:
        print('\n[fb_test] Exiting loop')
    return 0


if __name__ == '__main__':
    sys.exit(main())
