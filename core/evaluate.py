# evaluate.py - Run this AFTER training to generate Evaluate_results.csv
import pandas as pd
import torch, re
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

def normalize_text(text):
    text = re.sub(r'\s+', ' ', str(text).strip())
    text = re.sub(r'[।.,!?]+$', '', text)
    return text.strip()

def levenshtein_distance(s1, s2):
    if len(s1) < len(s2): return levenshtein_distance(s2, s1)
    if len(s2) == 0: return len(s1)
    prev = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        curr = [i + 1]
        for j, c2 in enumerate(s2):
            ins = prev[j + 1] + 1
            del_ = curr[j] + 1
            sub = prev[j] + (c1 != c2)
            curr.append(min(ins, del_, sub))
        prev = curr
    return prev[-1]

def character_error_rate(hyp, ref):
    return levenshtein_distance(hyp, ref) / len(ref) if ref else 0.0

class HindiCorrector:
    def __init__(self, model_path="./hindi_correction_model"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(self.device)
        self.model.eval()
    
    def correct(self, text):
        inputs = self.tokenizer(
            f"hindi correct: {text.strip()}",
            return_tensors="pt",
            max_length=128,
            truncation=True,
            padding="max_length"
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=128,
                num_beams=5,
                early_stopping=True,
                repetition_penalty=1.2
            )
        
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

def evaluate(eval_file="eval.csv", output_file="Evaluate_results.csv"):
    df = pd.read_csv(eval_file)
    print(f"Loaded {len(df)} samples from {eval_file}")
    
    # Handle actual column names in YOUR eval.csv
    raw_col = "Hindi_raw"
    expected_col = "expected_outputs"
    
    corrector = HindiCorrector()
    
    results = []
    exact_matches = 0
    total_cer = 0.0
    
    for idx in range(len(df)):
        raw_input = str(df.iloc[idx][raw_col]).strip()
        expected = str(df.iloc[idx][expected_col]).strip()
        
        if not raw_input or raw_input == "nan":
            continue
        
        predicted = corrector.correct(raw_input)
        norm_pred = normalize_text(predicted)
        norm_expected = normalize_text(expected)
        
        is_exact = norm_pred == norm_expected
        cer = character_error_rate(norm_pred, norm_expected)
        
        if is_exact: exact_matches += 1
        total_cer += cer
        
        results.append({
            "raw_input": raw_input,
            "expected_output": expected,
            "predicted": predicted,
            "exact_match": is_exact,
            "cer": cer
        })
        
        if (idx + 1) % 50 == 0:
            print(f"  Processed {idx+1}/{len(df)} samples...")
    
    total_valid = len(results)
    exact_match_pct = (exact_matches / total_valid) * 100
    avg_cer = total_cer / total_valid
    
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    
    print("\n" + "="*70)
    print("EVALUATION COMPLETE")
    print("="*70)
    print(f"Total Samples:        {total_valid}")
    print(f"Exact Match Accuracy: {exact_match_pct:.2f}%")
    print(f"Average CER:          {avg_cer:.4f}")
    print(f"Results saved to: {output_file}")
    
    return results_df

if __name__ == "__main__":
    evaluate("eval.csv", "Evaluate_results.csv")