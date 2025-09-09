"""Command-line entrypoint."""
import argparse
import time
import threading
import cv2
import numpy as np
import sys
import os

from .camera import Camera
from .detector import FaceMeshDetector
from .renderer import draw_wireframe
from .server import MJPEGServer


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--headless', action='store_true', help='Run headless MJPEG streamer')
    p.add_argument('--preview', action='store_true', help='Open a local preview window')
    p.add_argument('--fb', action='store_true', help='Use Linux framebuffer (/dev/fb0) for fullscreen output (RPi headless)')
    p.add_argument('--sdl', action='store_true', help='Use SDL/pygame renderer (desktop or framebuffer)')
    p.add_argument('--port', type=int, default=8080)
    p.add_argument('--device', default=0)
    p.add_argument('--no-detect', action='store_true', help='Bypass MediaPipe detection (write raw mirrored frames)')
    p.add_argument('--picam2', action='store_true', help='Prefer Picamera2 backend (Raspberry Pi libcamera)')
    args = p.parse_args()
    # If no mode flags provided, pick a sensible default: preview when a display is available,
    # otherwise run headless (MJPEG streamer) for headless devices like RPi.
    if not (args.preview or args.fb or args.sdl or args.headless):
        has_display = bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))
        if has_display:
            args.preview = True
        else:
            args.headless = True

    # If framebuffer mode requested, force preview off to avoid conflicting branches
    if args.fb:
        if args.preview:
            print('CLI: --fb specified; disabling preview window to use framebuffer', file=sys.stderr)
        args.preview = False

    print(f'CLI: args={args}', file=sys.stderr)
    print('CLI: starting main', file=sys.stderr)

    cam = Camera(device=int(args.device), prefer_picam2=args.picam2)
    ok = cam.open()
    print(f'CLI: camera.open returned {ok}', file=sys.stderr)
    if not ok:
        print('Failed to open camera', file=sys.stderr)
        return

    detector = None if args.no_detect else FaceMeshDetector()
    show_video = args.preview
    use_fb = args.fb
    fb_available = False
    fb_info = None
    if use_fb:
        try:
            from .fb_display import show_frame_fb, get_fb_info
            fb_info = get_fb_info()
            if fb_info is None:
                print('Framebuffer: NOT available (get_fb_info returned None)', file=sys.stderr)
            else:
                print(f'Framebuffer: detected {fb_info[0]}x{fb_info[1]} bpp={fb_info[2]}', file=sys.stderr)
            fb_available = fb_info is not None
        except Exception as e:
            print(f'Framebuffer: error initializing ({e})', file=sys.stderr)
            fb_available = False

    latest_frame = {'frame': None}

    def frame_getter():
        return latest_frame['frame']

    server = MJPEGServer(frame_getter)

    if args.headless:
        t = threading.Thread(target=server.run, kwargs={'host':'0.0.0.0','port':args.port}, daemon=True)
        t.start()
        print(f'MJPEG server running on port {args.port}')
    print('CLI: server thread started (if headless requested)', file=sys.stderr)
    # If SDL is requested, run SDL renderer in main thread and do capture in a background thread
    if args.sdl:
        try:
            from .sdl_renderer import SDLRenderer
        except Exception:
            print('pygame not available; install requirements and try again')
            return

        renderer = SDLRenderer(fullscreen=False)

        def capture_loop_sdl():
            try:
                while True:
                    ret, frame = cam.read()
                    if not ret:
                        time.sleep(0.01)
                        continue

                    frame = cv2.flip(frame, 1)
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = detector.process(rgb)
                    out = np.zeros_like(frame)
                    if results and getattr(results, 'multi_face_landmarks', None):
                        if results.multi_face_landmarks:
                            lm = results.multi_face_landmarks[0]
                            out = draw_wireframe(frame, lm, show_video=show_video)
                    else:
                        out = np.zeros_like(frame)

                    renderer.set_frame(out)
            except Exception:
                pass

        t = threading.Thread(target=capture_loop_sdl, daemon=True)
        t.start()

        try:
            renderer.run()
        finally:
            detector.close()
            cam.close()

        return

    # Normal mode (no GL): run capture+detection in main loop and optionally show preview or write to framebuffer
    if use_fb and fb_available:
        print('CLI: framebuffer output ENABLED', file=sys.stderr)
        # Force showing underlying video in framebuffer mode (preview flag is off)
        show_video = True
        # Immediate test pattern write (black frame) before loop
        try:
            test_frame = np.zeros((fb_info[1], fb_info[0], 3), dtype=np.uint8)
            show_frame_fb(test_frame)
            print('CLI: initial fb test frame written', file=sys.stderr)
        except Exception as e:
            print(f'CLI: initial fb test frame FAILED {e}', file=sys.stderr)
    elif use_fb and not fb_available:
        print('CLI: framebuffer requested but NOT available; falling back to headless behavior', file=sys.stderr)

    frame_counter = 0
    first_fb_write = True
    try:
        while True:
            ret, frame = cam.read()
            if not ret:
                time.sleep(0.01)
                continue

            # Mirror the camera input so it behaves like a mirror (both preview and mesh)
            frame = cv2.flip(frame, 1)

            if detector is None:
                out = frame if show_video else np.zeros_like(frame)
            else:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = detector.process(rgb)
                out = np.zeros_like(frame)
                if results and getattr(results, 'multi_face_landmarks', None):
                    if results.multi_face_landmarks:
                        lm = results.multi_face_landmarks[0]
                        out = draw_wireframe(frame, lm, show_video=show_video)
            # Add a small moving indicator so framebuffer updates are visible even if frame static/black
            if use_fb and fb_available:
                h, w = out.shape[:2]
                x = (frame_counter * 5) % w
                y = (frame_counter * 3) % h
                cv2.rectangle(out, (x, y), (x+10, y+10), (0, 0, 255), -1)

            latest_frame['frame'] = out

            # display: preview window or framebuffer (headless)
            if args.preview:
                cv2.imshow('face3dpy', out)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('v'):
                    show_video = not show_video
                if key == ord('q'):
                    break
            elif use_fb and fb_available:
                ok = show_frame_fb(out)
                frame_counter += 1
                if first_fb_write:
                    print(f'CLI: first fb write ok={ok}', file=sys.stderr)
                    first_fb_write = False
                if frame_counter % 30 == 0:
                    print(f'CLI: fb write frame={frame_counter} ok={ok} show_video={show_video}', file=sys.stderr)
                if not ok:
                    print(f'Framebuffer: write failed at frame {frame_counter} (disabling further fb writes)', file=sys.stderr)
                    fb_available = False
            else:
                # headless / no display branch
                if frame_counter == 0 and not args.preview and not (use_fb and fb_available):
                    print('CLI: headless loop (no preview/fb) active', file=sys.stderr)
                time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        detector.close()
        cam.close()


if __name__ == '__main__':
    main()
