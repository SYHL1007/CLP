import argparse
from collections import defaultdict
from src.utils import setup_logger, load_config, load_json, save_json
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from pathlib import Path

logger = setup_logger(__name__)

def process_user(user_data: dict, is_target: bool) -> tuple:
    user_id = user_data['id']
    profile = user_data.get('profile', [])
    
    domain_counts = defaultdict(int)
    for item in profile:
        domain_counts[item['category']] += 1
        
    meta = {
        "total_posts": len(profile),
        "domain_counts": dict(domain_counts)
    }
    
    if is_target:
        current_category = user_data.get('category', 'unknown')
        meta["current_category"] = current_category
        meta["history_match_current_domain_count"] = domain_counts.get(current_category, 0)
        
    return user_id, meta

def process_dataset(input_path: str, output_path: str, is_target: bool, num_workers: int):
    logger.info(f"Processing {input_path} (Target: {is_target})...")
    data = load_json(input_path)
    
    results = {}
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(process_user, u, is_target) for u in data]
        
        for future in tqdm(as_completed(futures), total=len(futures), desc=f"Extracting {Path(input_path).name}"):
            uid, meta = future.result()
            results[uid] = meta
            
    save_json(results, output_path)
    logger.info(f"Saved {len(results)} users to {output_path}")

def main(config: dict, split: str):
    workers = config['retrieval'].get('num_workers', 4)
    if split in ['candidates', 'all']:
        process_dataset(config['data']['raw_candidates'], config['data']['meta_candidates'], is_target=False, num_workers=workers)
    if split in ['val', 'all']:
        process_dataset(config['data']['raw_val'], config['data']['meta_val'], is_target=True, num_workers=workers)
    if split in ['test', 'all']:
        process_dataset(config['data']['raw_test'], config['data']['meta_test'], is_target=True, num_workers=workers)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--split", type=str, choices=["candidates", "val", "test", "all"], default="all")
    args = parser.parse_args()
    main(load_config(args.config), args.split)