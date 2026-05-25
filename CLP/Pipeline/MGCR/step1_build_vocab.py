import argparse
from src.utils import setup_logger, load_config, load_json, save_json
from tqdm import tqdm
from pathlib import Path

logger = setup_logger(__name__)

def build_vocab(config: dict):
    logger.info("Starting global category vocabulary building...")
    datasets = [
        config['data']['raw_candidates'],
        config['data']['raw_val'],
        config['data']['raw_test']
    ]
    
    categories = set()
    for path in datasets:
        try:
            data = load_json(path)
            for user in tqdm(data, desc=f"Scanning {Path(path).name}"):
                if "category" in user and user["category"]:
                    categories.add(user["category"])
                for item in user.get("profile", []):
                    if "category" in item and item["category"]:
                        categories.add(item["category"])
        except FileNotFoundError:
            logger.warning(f"File not found: {path}, skipping.")
            
    vocab = sorted(list(categories))
    save_json(vocab, config['data']['out_vocab'])
    logger.info(f"Vocabulary building completed. Total categories: {len(vocab)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str)
    args = parser.parse_args()
    build_vocab(load_config(args.config))