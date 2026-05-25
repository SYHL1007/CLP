from vllm import LLM
import argparse
import json
import os
import glob
from evaluation.evaluator import evaluator
import torch.distributed as dist

parser = argparse.ArgumentParser()

parser.add_argument("--evaluator_llm", type=str, required=True)
parser.add_argument("--inputs_addr", type=str, required=True)
parser.add_argument("--response_addr", type=str, required=True)
parser.add_argument("--score_addr", type=str, required=True)
parser.add_argument("--cache_dir", default="")
parser.add_argument("--tensor_parallel_size", type=int, default=2)
parser.add_argument("--max_length", type=int, default=12328)
parser.add_argument("--batch_mode", action="store_true", help="Batch processing mode: process multiple response files")
parser.add_argument("--response_pattern", type=str, default="*.json", help="File matching pattern in batch mode")
parser.add_argument("--output_dir", type=str, default="./scores", help="Output directory in batch mode")

def evaluate_single_file(inputs_addr, response_addr, score_addr, llm):
    with open(inputs_addr) as f:
        dataset = json.load(f)
        dataset_ids = set([data['id'] for data in dataset])
        
    with open(response_addr) as f:
        outputs = json.load(f)
        outputs_ids = set(outputs.keys())
    
    assert dataset_ids == outputs_ids, f"Dataset IDs and output IDs do not match in {response_addr}."
    assert all(len(outputs[data['id']]) > 0 for data in dataset), f"All outputs must have at least one response in {response_addr}."
    assert all(data['id'] in outputs for data in dataset), f"All dataset IDs must be present in outputs in {response_addr}."
    assert all(id in dataset_ids for id in outputs.keys()), f"All output IDs must be present in dataset in {response_addr}."
    assert all('output' in response for data in dataset for response in outputs[data['id']]), f"All responses must have an 'output' field in {response_addr}."

    queries = [data['question'] for data in dataset]
    ids = [data['id'] for data in dataset]
    details = [data['narrative'] for data in dataset]
    responses = [str(outputs[data['id']][0]['output']) if len(outputs[data['id']]) > 0 else "" for data in dataset]
    aspects = [data['rubric_aspects'] for data in dataset]
    
    print(f"Evaluating file: {response_addr}")
    scores = evaluator(queries, responses, details, aspects, llm)
    
    for id, score in zip(ids, scores['per_question_scores']):
       score['id'] = id
    
    os.makedirs(os.path.dirname(score_addr), exist_ok=True)
    
    with open(score_addr, 'w') as f:
        json.dump(scores, f, indent=4)
    
    print(f"Evaluation completed, results saved to: {score_addr}")
    return scores

def batch_evaluate(inputs_addr, response_dir, output_dir, llm, pattern="*.json"):
    os.makedirs(output_dir, exist_ok=True)
    
    response_files = glob.glob(os.path.join(response_dir, pattern))
    
    if not response_files:
        print(f"No files matching {pattern} found in {response_dir}")
        return
    
    print(f"Found {len(response_files)} response files")
    
    results = {}
    
    for response_file in response_files:
        base_name = os.path.basename(response_file)
        name_without_ext = os.path.splitext(base_name)[0]
        score_file = os.path.join(output_dir, f"{name_without_ext}_scores.json")
        
        try:
            scores = evaluate_single_file(inputs_addr, response_file, score_file, llm)
            results[response_file] = {
                "status": "success",
                "score_file": score_file,
                "scores": scores
            }
        except Exception as e:
            print(f"Error evaluating file {response_file}: {str(e)}")
            results[response_file] = {
                "status": "error",
                "error": str(e)
            }
    
    summary_file = os.path.join(output_dir, "batch_evaluation_summary.json")
    with open(summary_file, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"Batch evaluation completed, summary saved to: {summary_file}")
    return results

if __name__ == "__main__":
    args = parser.parse_args()
    
    print("Initializing evaluation model...")
    llm = LLM(args.evaluator_llm, download_dir=args.cache_dir, max_model_len=args.max_length, 
              tensor_parallel_size=args.tensor_parallel_size, enforce_eager=False)
    print("Evaluation model initialized")
    
    if args.batch_mode:
        print("Starting batch evaluation mode")
        batch_evaluate(
            inputs_addr=args.inputs_addr,
            response_dir=args.response_addr,
            output_dir=args.output_dir,
            llm=llm,
            pattern=args.response_pattern
        )
    else:
        print("Starting single file evaluation mode")
        evaluate_single_file(
            inputs_addr=args.inputs_addr,
            response_addr=args.response_addr,
            score_addr=args.score_addr,
            llm=llm
        )
    
    if dist.is_initialized():
        dist.destroy_process_group()
    
    print("Evaluation task completed")