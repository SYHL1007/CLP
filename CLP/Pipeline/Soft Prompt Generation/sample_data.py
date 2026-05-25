import json
import random
import argparse
import os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--train_file", type=str, default="sft_train_50.json")
    parser.add_argument("--rest_file", type=str, default="sft_rest_50.json")
    parser.add_argument("--ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    with open(args.input_file, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    cleaned_data = {}
    for data_id, generations in raw_data.items():
        valid = [item for item in generations if item.get("output", "").strip() and "[拦截]" not in item["output"]]
        if valid:
            cleaned_data[data_id] = valid

    all_keys = list(cleaned_data.keys())
    random.shuffle(all_keys)

    split_idx = int(len(all_keys) * args.ratio)
    train_dict = {k: cleaned_data[k] for k in all_keys[:split_idx]}
    rest_dict = {k: cleaned_data[k] for k in all_keys[split_idx:]}

    with open(args.train_file, 'w', encoding='utf-8') as f:
        json.dump(train_dict, f, indent=4, ensure_ascii=False)
    with open(args.rest_file, 'w', encoding='utf-8') as f:
        json.dump(rest_dict, f, indent=4, ensure_ascii=False)

if __name__ == "__main__":
    main()