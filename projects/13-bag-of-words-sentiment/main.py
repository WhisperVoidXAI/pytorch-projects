"""13 · Sentiment classification with Bag-of-Words.

Builds a Bag-of-Words vocabulary from scratch (unigrams + bigrams, so "not good" is its own
feature), trains a logistic-regression head in PyTorch and reports accuracy, precision,
recall and F1 on a held-out split. The corpus mixes hand-written reviews with template-generated
ones so the held-out set is large enough to be meaningful. Includes an interactive ``predict`` for new sentences.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import re

import torch
from torch import nn

from ptlab import base_parser, setup
from ptlab.metrics import classification_report, confusion_matrix

POSITIVE = [
    "I loved this movie",
    "This film was fantastic",
    "What a great experience",
    "Absolutely wonderful acting",
    "The story was touching and beautiful",
    "Brilliant direction and a great cast",
    "I really enjoyed it",
    "One of the best films this year",
    "A delightful and charming movie",
    "Amazing soundtrack and visuals",
    "The plot was clever and engaging",
    "Highly recommended, not boring at all",
    "I would watch it again",
    "Superb performances from everyone",
    "A masterpiece of modern cinema",
    "Funny, smart and heartfelt",
]
NEGATIVE = [
    "I hated this movie",
    "This film was terrible",
    "What a boring experience",
    "The acting was awful",
    "The story made no sense",
    "A complete waste of time",
    "I did not enjoy it",
    "One of the worst films ever",
    "Dull and predictable plot",
    "The soundtrack was annoying",
    "Not good at all",
    "I want my money back",
    "Poorly written and badly directed",
    "The ending was disappointing",
    "Too long and very slow",
    "I fell asleep halfway through",
]


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z']+", text.lower())
    return words + [f"{a} {b}" for a, b in zip(words, words[1:], strict=False)]  # unigrams + bigrams


class BagOfWords:
    """Minimal CountVectorizer: fit a vocabulary, then turn texts into binary presence vectors."""

    def fit(self, texts: list[str]) -> "BagOfWords":
        tokens = sorted({tok for text in texts for tok in tokenize(text)})
        self.vocab = {tok: i for i, tok in enumerate(tokens)}
        return self

    def transform(self, texts: list[str]) -> torch.Tensor:
        x = torch.zeros(len(texts), len(self.vocab))
        for row, text in enumerate(texts):
            for tok in tokenize(text):
                if tok in self.vocab:  # words never seen in training are ignored
                    x[row, self.vocab[tok]] = 1.0
        return x


def stratified_split(texts, labels, test_fraction: float, seed: int):
    gen = torch.Generator().manual_seed(seed)
    train_idx, test_idx = [], []
    for cls in sorted(set(labels)):
        idx = [i for i, y in enumerate(labels) if y == cls]
        idx = [idx[i] for i in torch.randperm(len(idx), generator=gen).tolist()]
        n_test = max(1, round(len(idx) * test_fraction))
        test_idx += idx[:n_test]
        train_idx += idx[n_test:]

    def pick(ids):
        return [texts[i] for i in ids], [labels[i] for i in ids]

    return (*pick(train_idx), *pick(test_idx))


SUBJECTS = [
    "the movie",
    "this film",
    "the story",
    "the acting",
    "the ending",
    "the soundtrack",
    "the cast",
    "the plot",
    "the direction",
    "this series",
]
POS_WORDS = [
    "great",
    "fantastic",
    "wonderful",
    "brilliant",
    "beautiful",
    "amazing",
    "excellent",
    "touching",
    "superb",
    "delightful",
    "not boring",
]
NEG_WORDS = [
    "terrible",
    "awful",
    "boring",
    "dull",
    "disappointing",
    "bad",
    "horrible",
    "predictable",
    "weak",
    "annoying",
    "not good",
]
TEMPLATES = [
    "{s} was {w}",
    "i think {s} was really {w}",
    "honestly {s} is {w}",
    "{s} felt {w} to me",
    "what a {w} experience, {s} was {w}",
]


def build_corpus(seed: int, per_class: int = 120) -> tuple[list[str], list[int]]:
    """Hand-written reviews plus template-generated ones, so there is enough data to evaluate."""
    gen = torch.Generator().manual_seed(seed)

    def pick(options):
        return options[int(torch.randint(len(options), (1,), generator=gen))]

    texts, labels = POSITIVE + NEGATIVE, [1] * len(POSITIVE) + [0] * len(NEGATIVE)
    for label, words in ((1, POS_WORDS), (0, NEG_WORDS)):
        for _ in range(per_class):
            texts.append(pick(TEMPLATES).format(s=pick(SUBJECTS), w=pick(words)))
            labels.append(label)
    return texts, labels


class BoWClassifier(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(vocab_size, 1)

    def forward(self, x):
        return self.fc(self.dropout(x))


def main(argv=None) -> dict:
    args = base_parser(__doc__, epochs=200, lr=0.05).parse_args(argv)
    setup(args, "13-bow-sentiment")

    texts, labels = build_corpus(args.seed)
    print(f"corpus: {len(texts)} reviews")
    tr_text, tr_y, te_text, te_y = stratified_split(texts, labels, 0.25, args.seed)
    vectorizer = BagOfWords().fit(tr_text)
    x_train, x_test = vectorizer.transform(tr_text), vectorizer.transform(te_text)
    print(f"vocabulary: {len(vectorizer.vocab)} unigrams + bigrams")
    y_train = torch.tensor(tr_y, dtype=torch.float32).unsqueeze(1)

    model = BoWClassifier(x_train.shape[1])
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-3)
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss = criterion(model(x_train), y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch % max(1, args.epochs // 4) == 0:
            print(f"epoch {epoch:>4} | loss {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        preds = (model(x_test) > 0).long().view(-1)
    text, report = classification_report(confusion_matrix(preds, te_y, 2), ["negative", "positive"])
    print(text)

    def predict(sentence: str) -> float:
        with torch.no_grad():
            return torch.sigmoid(model(vectorizer.transform([sentence]))).item()

    for s in ["a great and touching film", "boring and too long", "the plot was not good"]:
        print(f"P(positive | {s!r}) = {predict(s):.2f}")
    return report


if __name__ == "__main__":
    main()
