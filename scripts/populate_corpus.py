"""Historical corpus population entry point (retired to avoid circular qrels)."""

import logging


def main() -> None:
    logging.error(
        "Retired: retrieval predictions must never be used as reference labels. "
        "Use scripts/benchmark_independent.py or scripts/benchmark_evidence.py "
        "with the frozen, manually labeled datasets instead. "
        "Existing historical datasets are left unchanged."
    )
    raise SystemExit(2)


if __name__ == "__main__":
    main()
