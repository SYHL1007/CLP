from vllm import LLM, SamplingParams
import argparse
from data.dataset import load_dataset
import json
import json5
import os
from vllm.lora.request import LoRARequest
import datasets
import re
from tqdm.asyncio import tqdm
import asyncio
from openai import AsyncOpenAI

def clean_markdown(text):
    """
    Clean markdown format, return plain text.
    """
    if not text:
        return text
    
    text = re.sub(r'```[\w]*\n.*?\n```', '', text, flags=re.DOTALL)
    text = re.sub(r'`([^`]+)`', r'\1', text)
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
    text = re.sub(r'\*(.*?)\*', r'\1', text)
    text = re.sub(r'^#+\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    text = re.sub(r'!\[([^\]]*)\]\([^)]+\)', r'\1', text)
    text = re.sub(r'^[\s]*[-*+]\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'^[\s]*\d+\.\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'^>\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'^---+\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'\n\s*\n', '\n\n', text)
    text = text.strip()
    
    return text

# ================= Prompt Definitions =================

_NARRATIVE_SYSTEM_PROMPT = """You are a personalized Q&A expert whose goal is to generate tailored answers to users' questions. Your task is to provide a comprehensive response that addresses the user's current question based on their detailed narrative.
Your input:
    - The user's current question.
    - The user's detailed narrative describing the current question.
Your output: You should produce a personalized answer to the user's current question that fully accounts for the user's narrative."""

_NARRATIVE_USER_PROMPT = """
# query narrative:
{narrative}
# current query:
{question}
"""

def apply_chat_template(conversation, tokenizer, tokenize=True, add_generation_prompt=False):
    try:
        return tokenizer.apply_chat_template(conversation, tokenize=tokenize,
                                            add_generation_prompt=add_generation_prompt)
    except Exception as e:
        if str(e) == "System role not supported":
            conversation_new = []
            system_prompt = conversation[0]['content']
            user_prompt = conversation[1]['content']
            new_user_prompt = system_prompt + "\n\n" + user_prompt
            conversation_new.append({"role": "user", "content": new_user_prompt, "type": "text"})
            return tokenizer.apply_chat_template(conversation_new, tokenize=tokenize,
                                                add_generation_prompt=add_generation_prompt)
        else:
            raise e

# ================= Formatters =================

def get_narrative_formatter(tokenizer, proprietary_llm=False):
    def formatter(data):
        texts = []
        for i in range(len(data['question'])):
            conversation = [
                {"role": "system", "content": _NARRATIVE_SYSTEM_PROMPT, "type": "text"},
                {"role": "user", "content": _NARRATIVE_USER_PROMPT.format(narrative=data['narrative'][i], question=data['question'][i]), "type": "text"}
            ]
            text = conversation if proprietary_llm else apply_chat_template(conversation, tokenizer, tokenize=False, add_generation_prompt=True)
            texts.append(text)
        return texts
    return formatter

# ================= Dataset Preparation =================

def prepare_prompts(dataset, formater):
    reshaped_dataset = {
        "question": [],
        "id": [],
        "narrative": []
    }
    for data in dataset:
        reshaped_dataset["question"].append(data["question"])
        reshaped_dataset["id"].append(data["id"])
        reshaped_dataset["narrative"].append(data.get("narrative", ""))
        
    return formater(reshaped_dataset)

def load_llm(model_addr, cache_dir):
    adapter_config_path = os.path.join(model_addr, "adapter_config.json")
    if not os.path.exists(adapter_config_path):
        return LLM(model_addr, download_dir=cache_dir), None
    with open(adapter_config_path, "r") as f:
        config = json.load(f)
        base_model = config.get("base_model_name_or_path")
    llm = LLM(base_model, download_dir=cache_dir, enable_lora=True)
    lora = LoRARequest("custom_lora", 1, lora_path=model_addr)
    return llm, lora

def apply_num_generation(dataset, num_generation):
    new_dataset = []
    ids = []
    for data in dataset:
        for i in range(num_generation):
            new_dataset.append(data)
            ids.append(data["id"])
    return ids, new_dataset

# ==========================================================
# Official asynchronous concurrent request functions
# ==========================================================
async def fetch_api(prompt, client, model_name, sem, max_tokens, temperature, top_p):
    """Request a single API with a concurrency lock, catching exceptions internally and returning them as results."""
    async with sem:
        try:
            response = await client.chat.completions.create(
                model=model_name,
                messages=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p
            )
            return {"text": response.choices[0].message.content}
        except Exception as e:
            return e

async def batch_generate_api(prompts, client, model_name, concurrency, max_tokens, temperature, top_p):
    """Batch scheduling function, using gather for concurrent result collection."""
    sem = asyncio.Semaphore(concurrency)
    tasks = [fetch_api(p, client, model_name, sem, max_tokens, temperature, top_p) for p in prompts]
    
    return await tqdm.gather(*tasks, desc=f"🚀 Concurrently requesting API (Concurrency: {concurrency})")
# ==========================================================

parser = argparse.ArgumentParser()
parser.add_argument("--model_addr", type=str, required=True)
parser.add_argument("--inputs_addr", type=str, required=True)
parser.add_argument("--output_addr", type=str, required=True)
parser.add_argument("--temperature", type=float, default=0.7)
parser.add_argument("--top_p", type=float, default=0.95)
parser.add_argument("--max_tokens", type=int, default=4096)
parser.add_argument("--num_generated_outputs", type=int, default=1)
parser.add_argument("--max_retries", type=int, default=20)
parser.add_argument("--openai", action="store_true")
parser.add_argument("--api_key_addr", type=str, default="")
parser.add_argument("--base_url", type=str, default="", help="API URL (e.g., Aliyun DashScope)")
parser.add_argument("--cache_dir", default="")
parser.add_argument("--max_items", type=int, default=None)
parser.add_argument("--concurrency", type=int, default=100, help="Number of concurrent requests (only effective for API calls)")

if __name__ == "__main__":
    args = parser.parse_args()
    dataset_orig = load_dataset(args.inputs_addr, cache_dir=args.cache_dir)
    
    if args.max_items is not None and args.max_items > 0:
        dataset_orig = dataset_orig.select(range(min(args.max_items, len(dataset_orig))))
        print(f"Limited dataset size to {len(dataset_orig)} items.")
    
    dataset_orig = dataset_orig.to_list()
            
    ids, dataset = apply_num_generation(dataset_orig, args.num_generated_outputs)
    
    if args.openai:
        with open(args.api_key_addr, "r") as file:
            api_key = file.read().strip()
        is_proprietary_llm = True
        
        client = AsyncOpenAI(api_key=api_key, base_url=args.base_url)
        tokenizer = None
        lora_req = None
    else:
        llm, lora_req = load_llm(args.model_addr, args.cache_dir)
        tokenizer = llm.get_tokenizer()
        is_proprietary_llm = False
    
    # Strictly use the narrative formatter
    formater = get_narrative_formatter(tokenizer, proprietary_llm=is_proprietary_llm)
    prompts = prepare_prompts(dataset, formater)
    
    outputs_dict = {}
    temperature = args.temperature
    retries = 0
    
    while prompts:
        retries += 1
        wrongs = []
        sampling_params = SamplingParams(temperature=temperature, top_p=args.top_p, max_tokens=args.max_tokens, logprobs=1)
        
        if not args.openai:
            # Local vLLM logic
            if lora_req:
                print(lora_req)
            outputs = llm.generate(prompts, sampling_params, lora_request=lora_req)
        else:
            # Concurrent API call logic
            print(f"🚀 Initiating {len(prompts)} concurrent API requests, current concurrency: {args.concurrency}...")
            outputs = asyncio.run(batch_generate_api(
                prompts=prompts, 
                client=client, 
                model_name=args.model_addr, 
                concurrency=args.concurrency, 
                max_tokens=args.max_tokens, 
                temperature=temperature, 
                top_p=args.top_p
            ))
        
        for id, prompt, output in zip(ids, prompts, outputs):
            if id not in outputs_dict:
                outputs_dict[id] = []
            try:
                # Handle exceptions returned from async execution to trigger retries
                if isinstance(output, Exception):
                    raise output
                
                # Extract text content
                text_output = output.outputs[0].text if hasattr(output, 'outputs') else output['text']
                
                clean_text = clean_markdown(text_output)
                clean_text = clean_text.replace('\n', ' ').replace('\r', ' ')
                clean_text = re.sub(r'\s+', ' ', clean_text).strip()
                
                outputs_dict[id].append({
                        "prompt": prompt,
                        "output": clean_text,
                    }
                )
            except Exception as e:
                error_msg = str(e)
                if "400" in error_msg or "data_inspection_failed" in error_msg:
                    print(f"⚠️ Triggered safety audit or format error, giving up retry (ID: {id})")
                    outputs_dict[id].append({
                            "prompt": prompt,
                            "output": "[Blocked] API safety audit triggered, response refused", 
                        }
                    )
                    continue 
                
                # Original retry logic 
                if retries > args.max_retries:
                    outputs_dict[id].append({
                            "prompt": prompt,
                            "output": "",
                        }
                    )
                    continue
                if temperature < 1:
                    temperature += 0.1
                print(f"Generation Error (ID: {id}): {e}")
                wrongs.append((id, prompt))
        
        # Pack failed items for the next round
        prompts = []
        ids = []
        for wrong in wrongs:
            ids.append(wrong[0])
            prompts.append(wrong[1])
    
    with open(args.output_addr, "w") as file:
        json.dump(outputs_dict, file, indent=4, ensure_ascii=False)
    print("All generations completed and saved!")