import argparse
import torch
import torch.nn.functional as F
import numpy as np
from scipy.spatial.distance import cdist
from tqdm import tqdm
from src.utils import setup_logger, load_config, load_json, save_json

logger = setup_logger(__name__)

def build_prob_matrix(meta_dict: dict, vocab: list, epsilon: float) -> tuple:
    uids = list(meta_dict.keys())
    matrix = np.full((len(uids), len(vocab)), epsilon)
    vocab_to_idx = {cat: i for i, cat in enumerate(vocab)}
    
    for i, uid in enumerate(uids):
        counts = meta_dict[uid]['domain_counts']
        for cat, count in counts.items():
            if cat in vocab_to_idx:
                matrix[i, vocab_to_idx[cat]] += count
                
    row_sums = matrix.sum(axis=1, keepdims=True)
    prob_matrix = matrix / row_sums
    return uids, prob_matrix


def main(config: dict, split: str):
    logger.info(f"--- Starting HIGH-EFFICIENCY retrieval for split: {split.upper()} ---")
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device set to: {device}")
    
    vocab = load_json(config['data']['out_vocab'])
    cand_meta = load_json(config['data']['meta_candidates'])
    cand_embeds = torch.load(config['data']['embed_candidates'], weights_only=True)
    
    target_meta_path = config['data'][f'meta_{split}']
    target_embed_path = config['data'][f'embed_{split}']
    output_path = config['data'][f'result_{split}']
    
    target_meta = load_json(target_meta_path)
    target_embeds = torch.load(target_embed_path, weights_only=True)
    
    epsilon = config['retrieval']['smoothing_epsilon']
    alpha = config['retrieval']['alpha']
    top_k = config['retrieval']['top_k']
    micro_top_k_domains = config['retrieval'].get('micro_top_k_domains', 3)
    rerank_top_n = config['retrieval'].get('rerank_top_n', 800) 
    
    logger.info("Pre-loading embeddings into GPU VRAM...")
    
    for uid in cand_embeds:
        for cat in cand_embeds[uid]['domain_centers']:
            cand_embeds[uid]['domain_centers'][cat] = cand_embeds[uid]['domain_centers'][cat].to(device, dtype=torch.float32)
            cand_embeds[uid]['domain_records'][cat] = cand_embeds[uid]['domain_records'][cat].to(device, dtype=torch.float32)

    for uid in target_embeds:
        target_embeds[uid]['current_query_embed'] = target_embeds[uid]['current_query_embed'].to(device, dtype=torch.float32)
        for cat in target_embeds[uid]['domain_centers']:
            target_embeds[uid]['domain_centers'][cat] = target_embeds[uid]['domain_centers'][cat].to(device, dtype=torch.float32)
            target_embeds[uid]['domain_records'][cat] = target_embeds[uid]['domain_records'][cat].to(device, dtype=torch.float32)
            
    logger.info("VRAM Pre-loading complete.")
    
    cand_uids, cand_prob_matrix = build_prob_matrix(cand_meta, vocab, epsilon)
    results = {}
    
    for target_uid, v_meta in tqdm(target_meta.items(), desc=f"Retrieving {split.upper()}", dynamic_ncols=True):
        target_cat = v_meta['current_category']
        val_counts = v_meta['domain_counts']
        target_q_emb = target_embeds[target_uid]['current_query_embed'] 
        
        valid_indices = []
        noise_uids = [] 
        for i, uid in enumerate(cand_uids):
            if target_cat in cand_meta[uid]['domain_counts']:
                valid_indices.append(i)
            else:
                noise_uids.append(uid)
                
        if not valid_indices:
            results[target_uid] = {
                "target_current_category": target_cat,
                "target_history_match_count": v_meta.get("history_match_current_domain_count", 0),
                "top_10_candidates": [],
                "hard_negative_noise_uids": noise_uids 
            }
            continue
            
        valid_cand_uids = [cand_uids[i] for i in valid_indices]
        valid_cand_probs = cand_prob_matrix[valid_indices]
        
        val_prob = np.full((1, len(vocab)), epsilon)
        for cat, cnt in val_counts.items():
            if cat in vocab:
                val_prob[0, vocab.index(cat)] += cnt
        val_prob = val_prob / val_prob.sum()
        
        js_distances = cdist(val_prob, valid_cand_probs, metric='jensenshannon')[0]
        s_history_all = 1.0 - (js_distances ** 2)
        
        actual_rerank_n = min(len(valid_cand_uids), rerank_top_n)
        rerank_indices = np.argsort(s_history_all)[::-1][:actual_rerank_n]
        
        s_current_all = np.zeros(len(valid_cand_uids))
        
        for idx in rerank_indices:
            cand_uid = valid_cand_uids[idx]
            common_cats = set(val_counts.keys()) & set(cand_meta[cand_uid]['domain_counts'].keys())
            
            if not common_cats:
                continue
                
            cat_sims = []
            q_norm = F.normalize(target_q_emb.unsqueeze(0), p=2, dim=1) 
            
            for cat in common_cats:
                cand_matrix = cand_embeds[cand_uid]['domain_records'][cat]
                c_norm = F.normalize(cand_matrix, p=2, dim=1)
                
                sim_scores = torch.matmul(q_norm, c_norm.T)
                sim_sum = sim_scores.mean().item()
                
                cat_sims.append((cat, sim_sum))
            
            cat_sims.sort(key=lambda x: x[1], reverse=True)
            top_k_cats = [x[0] for x in cat_sims[:micro_top_k_domains]]
            
            domain_score_list = []
            for cat in top_k_cats:
                P_matrix = target_embeds[target_uid]['domain_records'][cat]
                C_matrix = cand_embeds[cand_uid]['domain_records'][cat]
                
                P_norm = F.normalize(P_matrix, p=2, dim=1)
                C_norm = F.normalize(C_matrix, p=2, dim=1)
                
                sim_matrix = torch.matmul(P_norm, C_norm.T)
                max_sim_per_record = sim_matrix.max(dim=1).values
                domain_score_list.append(max_sim_per_record.mean())
                
            if domain_score_list:
                s_current_all[idx] = torch.stack(domain_score_list).mean().item()
        
        final_scores = alpha * s_current_all + (1 - alpha) * s_history_all
        
        top_res_indices = np.argsort(final_scores)[::-1][:min(top_k, len(final_scores))]
        
        top_candidates = []
        for idx in top_res_indices:
            c_uid = valid_cand_uids[idx]
            top_candidates.append({
                "candidate_id": c_uid,
                "total_score": float(final_scores[idx]),
                "js_sim_score": float(s_history_all[idx]),
                "micro_cross_score": float(s_current_all[idx]), 
                "cand_match_current_domain_count": cand_meta[c_uid]['domain_counts'].get(target_cat, 0)
            })
            
        results[target_uid] = {
            "target_current_category": target_cat,
            "target_history_match_count": v_meta.get("history_match_current_domain_count", 0),
            "top_10_candidates": top_candidates,
            "hard_negative_noise_uids": noise_uids 
        }

    save_json(results, output_path)
    logger.info(f"Retrieval complete. Saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--split", type=str, choices=["val", "test", "train"], default="test")
    args = parser.parse_args()
    
    main(load_config(args.config), args.split)