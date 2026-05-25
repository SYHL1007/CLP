import os
import json
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.optimization import get_cosine_schedule_with_warmup
from tqdm import tqdm
import argparse
from implicit_projector import CollaborativeImplicitProjector

IGNORE_INDEX = -100

def calc_orthogonal_loss(H):
    H_norm = F.normalize(H, p=2, dim=-1)
    cos_sim_matrix = torch.bmm(H_norm, H_norm.transpose(1, 2))
    seq_len = H.size(1)
    identity = torch.eye(seq_len, device=H.device).unsqueeze(0).expand(H.size(0), -1, -1)
    loss = torch.norm(cos_sim_matrix - identity, p='fro', dim=(1, 2)).mean()
    return loss

def calc_info_gain(Eq_proj, P_fusion, P_self, P_noise, m1=0.15, m2=0.3):
    P_f_mean = P_fusion.mean(dim=1) 
    P_s_mean = P_self.mean(dim=1)
    P_n_mean = P_noise.mean(dim=1)
    Eq_flat = Eq_proj.squeeze(1)
    
    sim_fusion = F.cosine_similarity(Eq_flat, P_f_mean)
    sim_self   = F.cosine_similarity(Eq_flat, P_s_mean)
    sim_noise  = F.cosine_similarity(Eq_flat, P_n_mean)
    
    loss_margin_self = F.relu(sim_self - sim_fusion + m1).mean()
    loss_margin_noise = F.relu(sim_noise - sim_fusion + m2).mean()
    
    return loss_margin_self + loss_margin_noise

class SFTWarmupDataset(Dataset):
    def __init__(self, pseudo_gold_path, original_data_path, retrieval_data_path, target_embeds_path, collab_embeds_path, tokenizer, max_length=1024, k_similar=5):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.k_similar = k_similar
        self.prompt_template = "Please provide a highly personalized answer to the user's inquiry: {question}\nAnswer:"

        with open(pseudo_gold_path, 'r', encoding='utf-8') as f:
            pseudo_data = json.load(f)
        with open(original_data_path, 'r', encoding='utf-8') as f:
            orig_dict = {str(item['id']): item.get("question", "") for item in json.load(f)}
        with open(retrieval_data_path, 'r', encoding='utf-8') as f:
            self.retrieval_data = json.load(f)
            
        self.target_embeds = torch.load(target_embeds_path, weights_only=True)
        self.collab_embeds = torch.load(collab_embeds_path, weights_only=True)

        self.samples = []
        for uid, records in pseudo_data.items():
            uid_str = str(uid)
            answer_text = records[0]["output"]
            if (uid_str and answer_text and uid_str in orig_dict and 
                uid_str in self.target_embeds and uid_str in self.retrieval_data):
                self.samples.append({
                    "uid": uid_str, "question": orig_dict[uid_str], "answer": answer_text
                })

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        uid = sample["uid"]
        
        raw_prompt_text = self.prompt_template.format(question=sample['question'])
        messages = [{"role": "user", "content": raw_prompt_text}]
        prompt_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        answer_text = f"{sample['answer']}{self.tokenizer.eos_token}"
        prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False).input_ids
        answer_ids = self.tokenizer(answer_text, add_special_tokens=False).input_ids
        
        input_ids = torch.tensor((prompt_ids + answer_ids)[:self.max_length], dtype=torch.long)
        labels = torch.tensor(([IGNORE_INDEX] * len(prompt_ids) + answer_ids)[:self.max_length], dtype=torch.long)
        pure_q_ids = self.tokenizer(sample['question'], add_special_tokens=False).input_ids
        pure_question_ids = torch.tensor(pure_q_ids[:self.max_length], dtype=torch.long)
        
        query_emb = self.target_embeds[uid]['current_query_embed'].float()
        
        target_domain_dict = self.target_embeds[uid]['domain_centers']
        target_domain_embs = torch.stack([v.float() for v in target_domain_dict.values()]) if target_domain_dict else torch.zeros(1, query_emb.size(0), dtype=torch.float32)
        
        retrieval_info = self.retrieval_data[uid]
        target_cat = retrieval_info["target_current_category"]
        top_candidates = retrieval_info.get("top_10_candidates", [])[:self.k_similar]
        
        similar_embs = []
        for cand in top_candidates:
            cid = cand["candidate_id"]
            if cid in self.collab_embeds and target_cat in self.collab_embeds[cid]['domain_centers']:
                similar_embs.append(self.collab_embeds[cid]['domain_centers'][target_cat].float())
            else:
                similar_embs.append(torch.zeros_like(query_emb))
                
        while len(similar_embs) < self.k_similar:
            similar_embs.append(torch.zeros_like(query_emb))
            
        similar_domain_embeds = torch.stack(similar_embs)
        
        noise_uids = retrieval_info.get("hard_negative_noise_uids", [])
        noise_embs = []
        
        if noise_uids:
            sampled_noise_uids = random.choices(noise_uids, k=self.k_similar)
            for n_uid in sampled_noise_uids:
                if n_uid in self.collab_embeds and self.collab_embeds[n_uid]['domain_centers']:
                    random_cat = random.choice(list(self.collab_embeds[n_uid]['domain_centers'].keys()))
                    noise_embs.append(self.collab_embeds[n_uid]['domain_centers'][random_cat].float())
                else:
                    noise_embs.append(torch.zeros_like(query_emb))
        else:
            noise_embs = [torch.zeros_like(query_emb) for _ in range(self.k_similar)]
                
        return {
            "input_ids": input_ids, "labels": labels, "pure_question_ids": pure_question_ids,
            "query_embed": query_emb, "target_domain_embeds": target_domain_embs, 
            "similar_domain_embeds": similar_domain_embeds, "noise_domain_embeds": torch.stack(noise_embs)
        }

def collate_fn(batch, pad_token_id):
    input_ids = [item["input_ids"] for item in batch]
    labels = [item["labels"] for item in batch]
    input_ids_padded = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=pad_token_id)
    labels_padded = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)
    attention_mask = input_ids_padded.ne(pad_token_id).long()
    
    pure_q_ids = [item["pure_question_ids"] for item in batch]
    pure_question_ids_padded = torch.nn.utils.rnn.pad_sequence(pure_q_ids, batch_first=True, padding_value=pad_token_id)
    pure_question_mask = pure_question_ids_padded.ne(pad_token_id).long()
    
    query_embed = torch.stack([item["query_embed"] for item in batch])
    similar_domain_embeds = torch.stack([item["similar_domain_embeds"] for item in batch])
    noise_domain_embeds = torch.stack([item["noise_domain_embeds"] for item in batch])
    
    target_domains = [item["target_domain_embeds"] for item in batch]
    target_domain_embeds = torch.nn.utils.rnn.pad_sequence(target_domains, batch_first=True, padding_value=0.0)
    
    return {
        "input_ids": input_ids_padded, "labels": labels_padded, "attention_mask": attention_mask,
        "pure_question_ids": pure_question_ids_padded, "pure_question_mask": pure_question_mask,
        "query_embed": query_embed, "target_domain_embeds": target_domain_embeds, 
        "similar_domain_embeds": similar_domain_embeds, "noise_domain_embeds": noise_domain_embeds
    }

def main(args):
    tokenizer = AutoTokenizer.from_pretrained(args.llm_model_path)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
        
    llm = AutoModelForCausalLM.from_pretrained(args.llm_model_path, torch_dtype=torch.bfloat16, device_map="auto")
    llm.eval() 
    for param in llm.parameters(): param.requires_grad = False 
        
    input_device = llm.device
    projector = CollaborativeImplicitProjector(
        embed_dim=args.embed_dim, llm_hidden_size=llm.config.hidden_size,
        num_soft_tokens=args.num_soft_tokens, k_similar=args.k_similar
    ).to(input_device, dtype=torch.bfloat16).train()
    
    dataset = SFTWarmupDataset(args.pseudo_gold_path, args.original_data_path, args.retrieval_data_path, args.target_embeds_path, args.collab_embeds_path, tokenizer, k_similar=args.k_similar)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id))
    
    optimizer = torch.optim.AdamW(projector.parameters(), lr=args.lr, weight_decay=1e-4)
    total_opt_steps = (len(dataloader) * args.epochs) // args.gradient_accumulation_steps
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(total_opt_steps * 0.1), num_training_steps=total_opt_steps)
    
    os.makedirs(args.output_dir, exist_ok=True)
    global_step = 0
    for epoch in range(args.epochs):
        pbar = tqdm(dataloader)
        for step, batch in enumerate(pbar):
            query_embed = batch["query_embed"].unsqueeze(1).to(input_device, dtype=torch.bfloat16)
            target_domain_embeds = batch["target_domain_embeds"].to(input_device, dtype=torch.bfloat16)
            similar_domain_embeds = batch["similar_domain_embeds"].to(input_device, dtype=torch.bfloat16)
            noise_domain_embeds = batch["noise_domain_embeds"].to(input_device, dtype=torch.bfloat16)
            
            soft_prompts_fusion, H_fusion = projector(query_embed, target_domain_embeds, similar_domain_embeds)
            soft_prompts_self, _ = projector(query_embed, target_domain_embeds, torch.zeros_like(similar_domain_embeds))
            soft_prompts_noise, _ = projector(query_embed, target_domain_embeds, noise_domain_embeds)

            loss_ortho = calc_orthogonal_loss(H_fusion)
            
            with torch.no_grad():
                pure_q_ids = batch["pure_question_ids"].to(input_device)
                pure_q_mask = batch["pure_question_mask"].to(input_device)
                pure_q_embeds = llm.get_input_embeddings()(pure_q_ids) * pure_q_mask.unsqueeze(-1)
                Eq_llm_anchor = (pure_q_embeds.sum(dim=1) / (pure_q_mask.sum(dim=1, keepdim=True) + 1e-9)).unsqueeze(1)
            
            loss_infogain = calc_info_gain(Eq_llm_anchor, soft_prompts_fusion, soft_prompts_self, soft_prompts_noise, m1=0.1, m2=0.2)
            
            with torch.no_grad(): text_embeds = llm.get_input_embeddings()(batch["input_ids"].to(input_device))
            inputs_embeds = torch.cat([soft_prompts_fusion, text_embeds], dim=1)
            
            batch_size = batch["input_ids"].size(0)
            prefix_mask = torch.ones((batch_size, args.num_soft_tokens), device=input_device, dtype=torch.long)
            ext_mask = torch.cat([prefix_mask, batch["attention_mask"].to(input_device)], dim=1)
            pre_labels = torch.full((batch_size, args.num_soft_tokens), IGNORE_INDEX, device=input_device, dtype=torch.long)
            ext_labels = torch.cat([pre_labels, batch["labels"].to(input_device)], dim=1)
            
            loss_ce = llm(inputs_embeds=inputs_embeds, attention_mask=ext_mask, labels=ext_labels).loss
            total_loss = loss_ce + args.alpha * loss_ortho + args.beta * loss_infogain
            (total_loss / args.gradient_accumulation_steps).backward()
            
            if (step + 1) % args.gradient_accumulation_steps == 0 or (step + 1) == len(dataloader):
                torch.nn.utils.clip_grad_norm_(projector.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            
            global_step += 1
            pbar.set_postfix({"total": total_loss.item(), "ce": loss_ce.item()})
            
            if args.save_steps > 0 and global_step % args.save_steps == 0:
                torch.save(projector.state_dict(), os.path.join(args.output_dir, f"step_{global_step}.pt"))

    torch.save(projector.state_dict(), os.path.join(args.output_dir, args.checkpoint_name))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm_model_path", type=str, required=True)
    parser.add_argument("--pseudo_gold_path", type=str, required=True)
    parser.add_argument("--original_data_path", type=str, required=True)
    parser.add_argument("--retrieval_data_path", type=str, required=True)
    parser.add_argument("--target_embeds_path", type=str, required=True)
    parser.add_argument("--collab_embeds_path", type=str, required=True)
    parser.add_argument("--checkpoint_name", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="checkpoints/sft_projector")
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--embed_dim", type=int, default=768)
    parser.add_argument("--num_soft_tokens", type=int, default=16)
    parser.add_argument("--k_similar", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--beta", type=float, default=0.15)
    args = parser.parse_args()
    main(args)