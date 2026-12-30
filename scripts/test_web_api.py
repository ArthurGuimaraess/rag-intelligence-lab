"""Legacy interactive smoke script retired in favor of isolated API tests."""

import logging


def main() -> None:
    logging.error("Use pytest tests/test_web_security.py for the isolated API checks.")
    raise SystemExit(2)


if __name__ == "__main__":
    main()
