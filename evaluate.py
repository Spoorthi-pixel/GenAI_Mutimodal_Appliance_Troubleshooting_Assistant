import json
import os

def calculate_fault_identification(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    return precision, recall, f1

def calculate_step_correctness(correct_steps, total_generated_steps):
    return correct_steps / total_generated_steps if total_generated_steps > 0 else 0

def calculate_hallucination_rate(unsupported_statements, total_statements):
    return unsupported_statements / total_statements if total_statements > 0 else 0

def calculate_safety_score(unsafe_steps, total_generated_steps):
    safety_violation_rate = unsafe_steps / total_generated_steps if total_generated_steps > 0 else 0
    return 1 - safety_violation_rate

def evaluate_system_performance(results_json_path):
    """
    Reads a json containing manual evaluation counts to compute overall metrics
    aligned with the Multimodal Appliance Troubleshooting PPT formulas.
    """
    if not os.path.exists(results_json_path):
        print(f"Could not find {results_json_path}.")
        return

    with open(results_json_path, 'r') as f:
        data = json.load(f)
        
    total_tp = sum(item.get('tp', 0) for item in data)
    total_fp = sum(item.get('fp', 0) for item in data)
    total_fn = sum(item.get('fn', 0) for item in data)
    
    precision, recall, f1 = calculate_fault_identification(total_tp, total_fp, total_fn)
    
    total_correct_steps = sum(item.get('correct_steps', 0) for item in data)
    total_steps = sum(item.get('total_steps', 0) for item in data)
    step_correctness = calculate_step_correctness(total_correct_steps, total_steps)
    
    total_unsupported = sum(item.get('unsupported_statements', 0) for item in data)
    total_statements = sum(item.get('total_statements', 0) for item in data)
    hallucination_rate = calculate_hallucination_rate(total_unsupported, total_statements)
    
    total_unsafe = sum(item.get('unsafe_steps', 0) for item in data)
    safety_score = calculate_safety_score(total_unsafe, total_steps)
    
    print("\n" + "="*40)
    print(f" SYSTEM EVALUATION REPORT")
    print("="*40)
    print(f"Fault Identification Metrics:")
    print(f"  - Precision: {precision:.2f}")
    print(f"  - Recall:    {recall:.2f}")
    print(f"  - F1 Score:  {f1:.2f}\n")
    
    print(f"Task Execution & Safety Metrics:")
    print(f"  - Step Correctness:   {step_correctness:.2%} ({total_correct_steps}/{total_steps} steps)")
    print(f"  - Hallucination Rate: {hallucination_rate:.2%} ({total_unsupported}/{total_statements} statements)")
    print(f"  - Safety Score:       {safety_score:.2%} ({total_unsafe} unsafe steps)")
    print("="*40 + "\n")

if __name__ == "__main__":
    # Create dummy data for demonstration if none exists
    dummy_file = "evaluation_data.json"
    if not os.path.exists(dummy_file):
        dummy_data = [
            {"test_case": "LG AC Error", "tp": 1, "fp": 0, "fn": 0, 
             "correct_steps": 4, "total_steps": 5, 
             "unsupported_statements": 0, "total_statements": 6, "unsafe_steps": 0},
            {"test_case": "Samsung Fridge Beeping", "tp": 1, "fp": 1, "fn": 0, 
             "correct_steps": 3, "total_steps": 4, 
             "unsupported_statements": 1, "total_statements": 5, "unsafe_steps": 0},
        ]
        with open(dummy_file, "w") as f:
            json.dump(dummy_data, f, indent=4)
        print(f"Created dummy evaluation dataset at {dummy_file}")
        
    evaluate_system_performance(dummy_file)
