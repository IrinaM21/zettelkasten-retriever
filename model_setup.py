"""
Script to download and save quantized embedding model locally.
Run this once to set up the model before using the retriever.
"""

import logging
from pathlib import Path
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def setup_model(
    model_name: str = "all-MiniLM-L6-v2",
    save_dir: str = "models/minilm-fp16",
    quantize: bool = True
):
    """
    Download, optionally quantize, and save the embedding model locally.

    Args:
        model_name: HuggingFace model name to download
        save_dir: Local directory to save the model
        quantize: Whether to convert to float16 (default True)
    """
    save_path = Path(save_dir)

    # Check if model already exists
    if save_path.exists():
        logger.info(f"Model already exists at {save_path}")
        response = input("Overwrite? (y/n): ").strip().lower()
        if response != 'y':
            logger.info("Skipping model setup")
            return

    logger.info(f"Downloading model: {model_name}")
    model = SentenceTransformer(model_name)

    if quantize:
        logger.info("Converting to float16...")
        model.half()

    # Save to local directory
    save_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving model to {save_path}")
    model.save(str(save_path))

    logger.info("✓ Model setup complete!")
    logger.info(f"  Location: {save_path.absolute()}")
    logger.info(f"  Quantized: {quantize}")


if __name__ == "__main__":
    logger.info("=" * 80)
    logger.info("EMBEDDING MODEL SETUP")
    logger.info("=" * 80)

    setup_model()

    logger.info("\nYou can now use the retriever - it will load from the local model.")
