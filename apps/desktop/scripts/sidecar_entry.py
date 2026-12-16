"""PyInstaller entry point: package-relative imports need a package context."""

from sement.sidecar import main

if __name__ == "__main__":
    raise SystemExit(main())
