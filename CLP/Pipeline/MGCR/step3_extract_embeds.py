import argparse
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer
from collections import defaultdict
from src.utils import setup_logger, load_config, load_json

logger = setup_logger(__name__)

def flatten_data(raw_data: list, is_target: bool):
    flat_texts = []
    for user in raw_data:
        uid = user['id']
        if is_target:
            query_text = user.get('question', '')
            flat_texts.append((uid, user['category'], True, query_text))
        
        for item in user.get('profile', []):
            flat_texts.append((uid, item['category'], False, item['text']))
    return flat_texts

@torch.no_grad()
def extract_embeddings(config: dict, raw_path: str, out_path: str, is_target: bool):
    logger.info(f"Extracting embeddings for {raw_path}...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(config['model']['encoder_name_or_path'])
    model = AutoModel.from_pretrained(config['model']['encoder_name_or_path'])
    num_gpus = torch.cuda.device_count()
    if num_gpus > 1:
        logger.info(f"Detected {num_gpus} GPUs! Enabling DataParallel...")
        model = torch.nn.DataParallel(model)
    
    model = model.to(device)
    model.eval()

    raw_data = load_json(raw_path)
    flat_items = flatten_data(raw_data, is_target)
    
    batch_size = config['model']['batch_size']
    embeds_dict = defaultdict(lambda: {"domain_centers": {}, "domain_records": {}})
    temp_domain_embeds = defaultdict(lambda: defaultdict(list))
    
    for i in tqdm(range(0, len(flat_items), batch_size), desc="Encoding"):
        batch = flat_items[i : i+batch_size]
        texts = [item[3] for item in batch]
        
        inputs = tokenizer(texts, padding=True, truncation=True, 
                           max_length=config['model']['max_length'], return_tensors="pt").to(device)
        outputs = model(**inputs)
        cls_embeds = outputs.last_hidden_state[:, 0, :].cpu() 
        
        for j, (uid, category, is_query, _) in enumerate(batch):
            if is_query:
                embeds_dict[uid]["current_query_embed"] = cls_embeds[j]
            else:
                temp_domain_embeds[uid][category].append(cls_embeds[j])
                
    logger.info("Stacking records into matrices and compressing to float16...")
    for uid, cats in tqdm(temp_domain_embeds.items(), desc="Compressing"):
        for cat, emb_list in cats.items():
            records_matrix = torch.stack(emb_list)
            mean_emb = records_matrix.mean(dim=0)
            
            embeds_dict[uid]["domain_centers"][cat] = mean_emb.to(torch.float16)
            embeds_dict[uid]["domain_records"][cat] = records_matrix.to(torch.float16)

    torch.save(dict(embeds_dict), out_path)
    logger.info(f"Embeddings saved to {out_path}")

def main(config: dict, split: str):
    logger.info(f"--- Starting embedding extraction for split: {split.upper()} ---")
    
    if split in ['candidates', 'all']:
        extract_embeddings(config, config['data']['raw_candidates'], config['data']['embed_candidates'], is_target=False)
        
    if split in ['val', 'all']:
        extract_embeddings(config, config['data']['raw_val'], config['data']['embed_val'], is_target=True)
        
    if split in ['test', 'all']:
        extract_embeddings(config, config['data']['raw_test'], config['data']['embed_test'], is_target=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--split", type=str, choices=["candidates", "val", "test", "all"], default="all")
    args = parser.parse_args()
    main(load_config(args.config), args.split)