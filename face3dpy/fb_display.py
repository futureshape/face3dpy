"""Framebuffer output helper for Linux framebuffer (/dev/fb0).

This is a minimal implementation that reads framebuffer info from sysfs
and writes raw frames to /dev/fb0. It supports 32bpp (BGRA), 24bpp (BGR)
and 16bpp (RGB565) common on Raspberry Pi. Writing to /dev/fb0 usually
requires root privileges.
"""
import os
import cv2
import numpy as np


def get_fb_info():
    fb_base = '/sys/class/graphics/fb0'
    try:
        with open(os.path.join(fb_base, 'virtual_size'), 'r') as f:
            vs = f.read().strip()
        width, height = map(int, vs.split(','))
        with open(os.path.join(fb_base, 'bits_per_pixel'), 'r') as f:
            bpp = int(f.read().strip())
        return width, height, bpp
    except Exception:
        return None


def bgr_to_rgb565(img):
    # img: HxWx3 BGR uint8
    r = (img[:, :, 2].astype(np.uint16) >> 3) & 0x1F
    g = (img[:, :, 1].astype(np.uint16) >> 2) & 0x3F
    b = (img[:, :, 0].astype(np.uint16) >> 3) & 0x1F
    rgb565 = (r << 11) | (g << 5) | b
    # ensure little-endian 16-bit
    return rgb565.astype('<u2').tobytes()


def show_frame_fb(frame):
    """Write `frame` (BGR numpy array) to /dev/fb0 scaled to framebuffer size.

    Returns True on success, False otherwise.
    """
    info = get_fb_info()
    if info is None:
        return False
    fb_w, fb_h, bpp = info

    # Resize frame to framebuffer resolution
    img = cv2.resize(frame, (fb_w, fb_h), interpolation=cv2.INTER_LINEAR)

    try:
        if bpp == 32:
            # expect BGRA ordering (4 bytes per pixel)
            if img.shape[2] == 3:
                bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
            else:
                bgra = img
            data = bgra.tobytes()
        elif bpp == 24:
            # BGR packed
            data = img.tobytes()
        elif bpp == 16:
            data = bgr_to_rgb565(img)
        else:
            # unsupported bpp
            return False

        # Write raw bytes to framebuffer
        with open('/dev/fb0', 'wb') as fb:
            fb.write(data)
        return True
    except PermissionError:
        return False
    except Exception:
        return False
