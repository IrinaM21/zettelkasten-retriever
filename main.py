"""
Main entry point for Zettelkasten note linking terminal interface.
"""

import logging
from cli import ZettelkastenCLI

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s: %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main entry point."""
    logger.info("=" * 80)
    logger.info("ZETTELKASTEN NOTE LINKER - SETUP")
    logger.info("=" * 80)

    notes_dir = input("Enter notes directory path (default: ./notes): ").strip()
    if not notes_dir:
        notes_dir = "./notes"

    cli = ZettelkastenCLI(notes_dir)
    cli.run()


if __name__ == "__main__":
    main()
