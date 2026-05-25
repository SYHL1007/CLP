import os
import json
import torch
import argparse
import subprocess
import torch.multiprocessing as mp
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from implicit_projector import CollaborativeImplicitProjector

def load_data(args):
    with open(args.test_data_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    with open(args.retrieval_data_path, 'r', encoding='utf-8') as f:
        retrieval_data = json.load(f)
        
    target_embeds = torch.load(args.target_embeds_path, map_location='cpu', weights_only=True)
    collab_embeds = torch.load(args.collab_embeds_path, map_location='cpu', weights_only=True)
    
    return test_data, retrieval_data, target_embeds, collab_embeds

def generate_worker(rank, world_size, args):
    device = torch.device(f"cuda:{rank}")
    print(f"[GPU {rank}] Starting process, loading model and data...")
    
    tokenizer = AutoTokenizer.from_pretrained(args.llm_model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
        
    llm = AutoModelForCausalLM.from_pretrained(args.llm_model_path, torch_dtype=torch.bfloat16).to(device)
    llm.config.use_cache = True
    llm.eval()
    
    projector = CollaborativeImplicitProjector(
        embed_dim=args.embed_dim,
        llm_hidden_size=llm.config.hidden_size,
        num_soft_tokens=args.num_soft_tokens,
        k_similar=args.k_similar
    ).to(device, dtype=torch.bfloat16)
    
    projector.load_state_dict(torch.load(args.projector_weight_path, map_location=device, weights_only=True))
    projector.eval()

    test_data, retrieval_data, target_embeds, collab_embeds = load_data(args)
    worker_data = test_data[rank::world_size]
    
    prompt_template = ("")

    rank_jsonl_path = args.output_response_path.replace(".json", f"_rank{rank}.jsonl")
    processed_ids = set()
    
    if os.path.exists(rank_jsonl_path):
        with open(rank_jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        record = json.loads(line)
                        processed_ids.add(record['id'])
                    except json.JSONDecodeError:
                        continue
        print(f"[GPU {rank}] Resumed {len(processed_ids)} historical records.")

    worker_data = [item for item in worker_data if str(item['id']) not in processed_ids]
    print(f"[GPU {rank}] Remaining data to process: {len(worker_data)} items")

    with open(rank_jsonl_path, 'a', encoding='utf-8') as f_jsonl:
        pbar = tqdm(range(0, len(worker_data), args.batch_size), 
                    desc=f"GPU {rank} Progress", position=rank)
        
        for i in pbar:
            batch_data = worker_data[i:i+args.batch_size]
            
            batch_uids = []
            batch_prompts = []
            query_embs_list = []
            target_embs_list = []
            similar_embs_list = []
            
            for item in batch_data:
                uid = str(item['id'])
                question = item.get('question', '')
                
                if uid not in target_embeds or uid not in retrieval_data:
                    error_record = {"id": uid, "result": [{"output": "Error: Missing embeddings or retrieval data."}]}
                    f_jsonl.write(json.dumps(error_record, ensure_ascii=False) + '\n')
                    f_jsonl.flush()
                    continue
                    
                raw_prompt_text = prompt_template.format(question=question)
                
                messages = [
                    {"role": "user", "content": raw_prompt_text}
                ]
                prompt_text = tokenizer.apply_chat_template(
                    messages, 
                    tokenize=False, 
                    add_generation_prompt=True
                )
                
                batch_prompts.append(prompt_text)
                batch_uids.append(uid)
                
                q_emb = target_embeds[uid]['current_query_embed'].float()
                query_embs_list.append(q_emb)
                
                target_domain_dict = target_embeds[uid]['domain_centers']
                if target_domain_dict:
                    t_embs = torch.stack([v.float() for v in target_domain_dict.values()])
                else:
                    t_embs = torch.zeros(1, q_emb.size(-1), dtype=torch.float32)
                target_embs_list.append(t_embs)
                
                target_cat = retrieval_data[uid]["target_current_category"]

                top_candidates = retrieval_data[uid].get("top_10_candidates", [])[:args.k_similar]

                s_embs = []
                for cand in top_candidates:
                    cid = cand["candidate_id"]
                    
                    if cid in collab_embeds and collab_embeds[cid]['domain_centers']:
                        if target_cat in collab_embeds[cid]['domain_centers']:
                            s_embs.append(collab_embeds[cid]['domain_centers'][target_cat].float())
                        else:
                            print(f"Warning: Target {uid} | Candidate {cid} | Missing category '{target_cat}'. Padding with zeros.")
                            s_embs.append(torch.zeros_like(q_emb))
                    else:
                        print(f"Warning: Target {uid} | Candidate {cid} missing in collab_embeds. Padding with zeros.")
                        s_embs.append(torch.zeros_like(q_emb))
                        
                while len(s_embs) < args.k_similar:
                    s_embs.append(torch.zeros_like(q_emb))
                    
                similar_embs_list.append(torch.stack(s_embs))
                
            if not batch_uids:
                continue

            batch_query_embs = torch.stack(query_embs_list).unsqueeze(1).to(device, dtype=torch.bfloat16)
            batch_similar_embs = torch.stack(similar_embs_list).to(device, dtype=torch.bfloat16)
            batch_target_embs = torch.nn.utils.rnn.pad_sequence(
                target_embs_list, batch_first=True, padding_value=0.0
            ).to(device, dtype=torch.bfloat16)
            
            with torch.no_grad():
                soft_prompts, _ = projector(batch_query_embs, batch_target_embs, batch_similar_embs)
                
                batch_size_actual = soft_prompts.size(0)
                combined_embeds_list = []
                
                for idx in range(batch_size_actual):
                    text_ids = tokenizer(batch_prompts[idx], return_tensors="pt").input_ids.to(device)
                    t_embs = llm.get_input_embeddings()(text_ids).squeeze(0) 
                    s_embs = soft_prompts[idx] 
                    
                    c_embs = torch.cat([s_embs, t_embs], dim=0) 
                    combined_embeds_list.append(c_embs)
                
                max_len = max([emb.size(0) for emb in combined_embeds_list])
                
                padded_embeds = []
                attention_masks = []
                
                for emb in combined_embeds_list:
                    pad_len = max_len - emb.size(0)
                    if pad_len > 0:
                        pad_tensor = torch.zeros((pad_len, emb.size(1)), device=device, dtype=emb.dtype)
                        padded_emb = torch.cat([pad_tensor, emb], dim=0)
                        mask = torch.cat([
                            torch.zeros(pad_len, device=device, dtype=torch.long),
                            torch.ones(emb.size(0), device=device, dtype=torch.long)
                        ], dim=0)
                    else:
                        padded_emb = emb
                        mask = torch.ones(emb.size(0), device=device, dtype=torch.long)
                        
                    padded_embeds.append(padded_emb)
                    attention_masks.append(mask)
                    
                inputs_embeds = torch.stack(padded_embeds)
                extended_attention_mask = torch.stack(attention_masks)
                
                output_ids = llm.generate(
                    inputs_embeds=inputs_embeds,
                    attention_mask=extended_attention_mask,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    do_sample=(args.temperature > 0),
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id
                )
                
            for idx, out_id in enumerate(output_ids):
                generated_text = tokenizer.decode(out_id, skip_special_tokens=True).strip()
                uid = batch_uids[idx]
                
                record = {"id": uid, "result": [{"output": generated_text}]}
                f_jsonl.write(json.dumps(record, ensure_ascii=False) + '\n')
                f_jsonl.flush()

    print(f"[GPU {rank}] Generation complete.")
    return

def main(args):
    world_size = torch.cuda.device_count()
    if world_size == 0:
        raise RuntimeError("No available GPUs detected!")
        
    print(f"Detected {world_size} GPUs. Starting distribution...")
    
    if world_size > 1:
        mp.spawn(generate_worker, args=(world_size, args), nprocs=world_size, join=True)
    else:
        generate_worker(0, 1, args)
        
    print("\n==============================================")
    print("All GPU processes completed successfully.")
    print("==============================================")
    
    final_results = {}
    for rank in range(world_size):
        rank_jsonl_path = args.output_response_path.replace(".json", f"_rank{rank}.jsonl")
        if os.path.exists(rank_jsonl_path):
            with open(rank_jsonl_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        try:
                            data = json.loads(line)
                            final_results[data['id']] = data['result']
                        except json.JSONDecodeError:
                            continue
                            
    os.makedirs(os.path.dirname(args.output_response_path), exist_ok=True)
    with open(args.output_response_path, 'w', encoding='utf-8') as f:
        json.dump(final_results, f, indent=4, ensure_ascii=False)
        
    for rank in range(world_size):
        rank_jsonl_path = args.output_response_path.replace(".json", f"_rank{rank}.jsonl")
        if os.path.exists(rank_jsonl_path):
            os.remove(rank_jsonl_path)
            
    print(f"Data merged. Saved to: {args.output_response_path}")
    
    if args.evaluate_immediately:
        print("\nEvaluation flag enabled. Starting evaluation script...")
        eval_python_path = "" 
        eval_cmd = [
            eval_python_path, args.evaluator_script_path,
            "--evaluator_llm", args.evaluator_llm,
            "--inputs_addr", args.test_data_path,
            "--response_addr", args.output_response_path,
            "--score_addr", args.output_score_path,
            "--max_length", str(args.eval_max_length)
        ]
        print(f"Executing: {' '.join(eval_cmd)}")
        try:
            subprocess.run(eval_cmd, check=True)
            print("Evaluation process finished.")
        except subprocess.CalledProcessError as e:
            print(f"Evaluation script failed: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm_model_path", type=str, required=True)
    parser.add_argument("--projector_weight_path", type=str, required=True)
    parser.add_argument("--test_data_path", type=str, required=True)
    parser.add_argument("--retrieval_data_path", type=str, required=True)
    parser.add_argument("--target_embeds_path", type=str, required=True)
    parser.add_argument("--collab_embeds_path", type=str, required=True)
    parser.add_argument("--output_response_path", type=str, default="results/sft_generated_responses.json")
    
    parser.add_argument("--embed_dim", type=int, default=768)
    parser.add_argument("--num_soft_tokens", type=int, default=16)
    parser.add_argument("--k_similar", type=int, default=5)
    
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--evaluate_immediately", action="store_true")
    parser.add_argument("--evaluator_script_path", type=str, default="evaluation/evaluator_script.py")
    parser.add_argument("--evaluator_llm", type=str, default="")
    parser.add_argument("--output_score_path", type=str, default="results/sft_scores.json")
    parser.add_argument("--eval_max_length", type=int, default=12328)
    args = parser.parse_args()
    main(args)