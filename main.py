"""
CLI runner for support ticket triage model.
"""

import sys
import pandas as pd
from triage_engine import train_and_eval, TEST_SAMPLES, EDGE_SAMPLES

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

def main():
    print("=" * 60)
    print(" Support Ticket Triage Assessment ")
    print("=" * 60)

    print("\n1. Training & Evaluating Models...")
    res = train_and_eval()
    print(f"Naive Bayes Accuracy:       {res['acc_nb']*100:.1f}%")
    print(f"Logistic Regression Accuracy: {res['acc_lr']*100:.1f}%")
    
    print("\nClassification Report (Logistic Regression):")
    print(pd.DataFrame(res['report_lr']).T.round(2))

    model = res['model']

    print("\n2. Testing 15 Unseen Sample Tickets (Mixed Categories):")
    print("-" * 60)
    for i, item in enumerate(TEST_SAMPLES, 1):
        out = model.predict_ticket(item['subject'], item['body'])
        status = "[REVIEW NEEDED]" if out['needs_human_review'] else "[AUTO-ROUTED]"
        print(f"#{i} [{out['priority']}] {out['subject']}")
        print(f"   Pred: {out['category']} ({out['confidence']}%) -> {status}")
        print(f"   Probs: {out['probabilities']}\n")

    print("3. Testing Edge Cases:")
    print("-" * 60)
    for item in EDGE_SAMPLES:
        out = model.predict_ticket(item['subject'], item['body'])
        print(f"Subject: {item['subject']} | Body: '{item['body']}'")
        print(f"   Pred: {out['category']} ({out['confidence']}%) -> {out['reason']}\n")

    print("4. Reflection Note:")
    print("-" * 60)
    print("With more data or time:\n"
          "1. Switch to sentence transformers / embeddings for deeper semantic intent.\n"
          "2. Support multi-label tagging (e.g. ticket is both Billing and Technical).\n"
          "3. Setup an active learning loop with human review feedback.")

if __name__ == "__main__":
    main()
