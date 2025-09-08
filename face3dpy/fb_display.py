"""Framebuffer output helper for Linux framebuffer (/dev/fb0).

Features / behavior:
 - Reads framebuffer geometry + bpp from sysfs once and caches it.
 - Keeps /dev/fb0 open (reduces per-frame open/close overhead).
 - Supports 32bpp (assumed little-endian ARGB8888 -> BGRA byte order),
     24bpp (BGR), and 16bpp (RGB565) which are common on Raspberry Pi.
 - Optional debug logging when environment variable FB_DEBUG is set
     (any non-empty value).

Notes:
 - On most Pi configurations using vc4-kms-v3d you still get a /dev/fb0
     compatible buffer owned by the kernel console; direct writes will
     stomp the console. Use with care in production.
 - For better performance / vsync use SDL2 kmsdrm rather than raw fb0.
 - This helper is a fallback for truly headless minimal environments.
"""
import os
import cv2
import numpy as np
import sys

_FB_CTX = {
        'inited': False,
        'w': None,
        'h': None,
        'bpp': None,
        'fh': None,
}

def _debug(msg):
    # Always on (was formerly gated by FB_DEBUG env)
    print(f'[fb_display] {msg}', file=sys.stderr)


def get_fb_info():
    """Return (width, height, bpp) or None on failure."""
    fb_base = '/sys/class/graphics/fb0'
    try:
        with open(os.path.join(fb_base, 'virtual_size'), 'r') as f:
            vs = f.read().strip()
        width, height = map(int, vs.split(','))
        with open(os.path.join(fb_base, 'bits_per_pixel'), 'r') as f:
            bpp = int(f.read().strip())
        return width, height, bpp
    except Exception as e:
        _debug(f'get_fb_info failed: {e}')
        return None

def _init_fb():
    if _FB_CTX['inited']:
        return True
    info = get_fb_info()
    if info is None:
        return False
    w, h, bpp = info
    try:
        fh = open('/dev/fb0', 'rb+')  # keep open for repeated writes
    except PermissionError:
        _debug('Permission denied opening /dev/fb0 (need root or video group)')
        return False
    except Exception as e:
        _debug(f'Failed to open /dev/fb0: {e}')
        return False
    _FB_CTX.update({'inited': True, 'w': w, 'h': h, 'bpp': bpp, 'fh': fh})
    _debug(f'Initialized framebuffer: {w}x{h} bpp={bpp}')
    return True


def bgr_to_rgb565(img):
    """Convert BGR888 image to packed little-endian RGB565 bytes."""
    r = (img[:, :, 2].astype(np.uint16) >> 3) & 0x1F
    g = (img[:, :, 1].astype(np.uint16) >> 2) & 0x3F
    b = (img[:, :, 0].astype(np.uint16) >> 3) & 0x1F
    rgb565 = (r << 11) | (g << 5) | b
    return rgb565.astype('<u2').tobytes()


def show_frame_fb(frame):
    """Write BGR frame to framebuffer; returns True on success.

    Frame is resized to the fb geometry if needed. Logs debug info when
    FB_DEBUG is set.
    """
    if not _init_fb():
        return False
    fb_w = _FB_CTX['w']
    fb_h = _FB_CTX['h']
    bpp = _FB_CTX['bpp']
    fh = _FB_CTX['fh']

    try:
        img = cv2.resize(frame, (fb_w, fb_h), interpolation=cv2.INTER_LINEAR)
        if bpp == 32:
            if img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
            data = img.tobytes()
        elif bpp == 24:
            data = img.tobytes()
        elif bpp == 16:
            data = bgr_to_rgb565(img)
        else:
            _debug(f'Unsupported bpp {bpp}')
            return False

        fh.seek(0)
        written = fh.write(data)
        fh.flush()
        expected = fb_w * fb_h * (bpp // 8)
        if written != expected:
            _debug(f'Partial write: {written}/{expected}')
        return True
    except Exception as e:
        _debug(f'write failed: {e}')
        return False
