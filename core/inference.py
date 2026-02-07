# inference.py - Production-ready correction engine
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import numpy as np

class HindiMedicalCorrector:
    def __init__(self, model_path="/content/drive/MyDrive/checkpoint-11250/"):
        print(f"Loading model from {model_path}...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(self.device)
        self.model.eval()
        print(f"Model loaded on {self.device}")

    def correct(self, text: str, top_k: int = 5) -> dict:
        # Preprocess input with task prefix
        input_text = f"hindi correct: {text.strip()}"

        # Tokenize
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            max_length=128,
            truncation=True,
            padding="max_length"
        ).to(self.device)

        # Generate top-k sequences with beam search
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_length=128,
                num_beams=top_k * 2,  # Wider beam for better diversity
                num_return_sequences=top_k,
                return_dict_in_generate=True,
                output_scores=True,
                early_stopping=True
            )

        # Decode sequences
        sequences = outputs.sequences
        sequence_scores = outputs.sequences_scores  # Log probabilities

        # Convert log probs to probabilities (softmax)
        probs = torch.softmax(sequence_scores, dim=0).cpu().numpy()

        # Decode and clean outputs
        corrections = []
        seen = set()  # Deduplicate identical outputs

        for i, seq in enumerate(sequences):
            decoded = self.tokenizer.decode(
                seq, skip_special_tokens=True, clean_up_tokenization_spaces=True
            ).strip()

            # Skip duplicates and empty outputs
            if decoded in seen or len(decoded) < 3:
                continue
            seen.add(decoded)

            corrections.append({
                "text": decoded,
                "score": float(probs[i])
            })

        # Sort by score (descending)
        corrections.sort(key=lambda x: x["score"], reverse=True)

        # Return top-k (after deduplication)
        top_corrections = corrections[:top_k]

        return {
            "best": top_corrections[0]["text"] if top_corrections else text,
            "alternatives": top_corrections,
            "confidence": top_corrections[0]["score"] if top_corrections else 0.0
        }

# Quick test
if __name__ == "__main__":
    corrector = HindiMedicalCorrector()

    test_cases = [
        "मुझे पेन में डड है",
        "उन्हें काशी और गले में डड है",
        "सर भारी लग रहा हे",
        "नाक में जलन है"  # Already correct
    ]

    for text in test_cases:
        print(f"\n{'='*50}")
        print(f"Input:    '{text}'")
        result = corrector.correct(text, top_k=3)
        print(f"Best:     '{result['best']}' (confidence: {result['confidence']:.2%})")
        print("Alternatives:")
        for i, alt in enumerate(result['alternatives'][:3], 1):
            print(f"  {i}. {alt['text']} ({alt['score']:.2%})")