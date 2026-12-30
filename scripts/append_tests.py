"""Retired one-off test generator; permanent tests now live in tests/."""

import logging


def main() -> None:
    logging.error("Retired: use pytest on the committed regression suite.")
    raise SystemExit(2)


if __name__ == "__main__":
    main()
