import json
import random
import argparse
import os

def split_data(input_path, target_path, candidate_path, target_size=800, seed=42):
    random.seed(seed)
    
    print(f"Reading dataset: {input_path}")
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if len(data) <= target_size:
        raise ValueError("Original data size is insufficient for the target split.")

    target_data = random.sample(data, target_size)
    
    target_ids = {item['id'] for item in target_data}
    candidate_data = [item for item in data if item['id'] not in target_ids]

    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    os.makedirs(os.path.dirname(candidate_path), exist_ok=True)

    with open(target_path, 'w', encoding='utf-8') as f:
        json.dump(target_data, f, ensure_ascii=False, indent=4)
        
    with open(candidate_path, 'w', encoding='utf-8') as f:
        json.dump(candidate_data, f, ensure_ascii=False, indent=4)

    print("Data splitting complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, required=True)
    parser.add_argument("--target_path", type=str, required=True)
    parser.add_argument("--candidate_path", type=str, required=True)
    parser.add_argument("--target_size", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    split_data(args.input_path, args.target_path, args.candidate_path, args.target_size, args.seed)