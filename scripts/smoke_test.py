"""安装后冒烟测试:验证 torch(CUDA)/ultralytics/music21/verovio 可用。

用法:
    .venv\\Scripts\\python.exe scripts/smoke_test.py
"""
import sys


def main():
    ok = True

    def check(name, fn):
        nonlocal ok
        try:
            print(f"[OK] {name}: {fn()}")
        except Exception as e:
            ok = False
            print(f"[FAIL] {name}: {e}", file=sys.stderr)

    check("numpy", lambda: __import__("numpy").__version__)
    check("torch", lambda: f"torch {__import__('torch').__version__}, "
                           f"cuda={__import__('torch').cuda.is_available()}, "
                           f"device={__import__('torch').cuda.get_device_name(0) if __import__('torch').cuda.is_available() else 'cpu'}")
    check("torchvision", lambda: __import__("torchvision").__version__)
    check("ultralytics", lambda: __import__("ultralytics").__version__)
    check("music21", lambda: __import__("music21").VERSION_STR)
    def verovio_version():
        import verovio
        for attr in ("getVersion", "__version__"):
            if hasattr(verovio, attr):
                v = getattr(verovio, attr)
                return v() if callable(v) else v
        return verovio.toolkit().getVersion()

    check("verovio", lambda: f"verovio {verovio_version()}")
    check("PIL", lambda: __import__("PIL").__version__)
    check("cv2", lambda: __import__("cv2").__version__)

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
