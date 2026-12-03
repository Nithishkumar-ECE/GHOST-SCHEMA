"""Module entrypoint for `python -m ghostschema`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
