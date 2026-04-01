import sys
sys.path.insert(0, 'backend')

from services.classifier import classify_ticket

test_texts = [
    "I was charged extra, payment money deducted wrong.",
    "My delivery is delayed, order not received yet.",
    "Payment deducted twice but also delivery issue.",
    "Just a general question about the app.",
]

print("Hybrid Classifier Tests (Keyword Fallback):")

for text in test_texts:
    result = classify_ticket(text)
    print(f"Text: {text[:80]}...")
    print(f"Primary: {result['primary_category']}")
    print(f"Categories: {result['categories']}")
    print(f"Confidence: {result['confidence']:.3f}")
    print("-" * 50)

