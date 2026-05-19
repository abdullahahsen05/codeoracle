from __future__ import annotations
from functools import lru_cache
from code_eval_harness.agents.schemas import Answer, KeepRateScore


@lru_cache(maxsize=1)
def _reward_model():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tokenizer = AutoTokenizer.from_pretrained("OpenAssistant/reward-model-deberta-v3-large-v2")
    model = AutoModelForSequenceClassification.from_pretrained(
        "OpenAssistant/reward-model-deberta-v3-large-v2",
        use_safetensors=False,
    )
    model.eval()
    return tokenizer, model


def grade(answer: Answer, question: str) -> KeepRateScore:
    import torch
    tokenizer, model = _reward_model()

    text = f"Question: {question[:300]}\nAnswer: {answer.claim[:400]}"
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)

    with torch.no_grad():
        logits = model(**inputs).logits
        # logits shape: (1, num_labels) — for regression model num_labels=1
        score = logits.squeeze().item()

    would_accept = score > 0.0
    return KeepRateScore(
        would_accept=would_accept,
        rationale=f"Reward model score={score:.3f} ({'accept' if would_accept else 'reject'})",
    )
