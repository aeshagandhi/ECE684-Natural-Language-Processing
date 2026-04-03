"""Pytorch."""

import nltk
import numpy as np
from numpy.typing import NDArray
import torch
from typing import List, Optional
from torch import nn
from collections import Counter
from matplotlib import pyplot as plt

FloatArray = NDArray[np.float64]

"""Note to myself: 
if nltk.download fails, try this:
open python session, run 'import nltk and nltk.download('gutenberg')'
in terminal, run: /Applications/Python\ 3.9/Install\ Certificates.command
then restart vscode and run file again
"""


def onehot(vocabulary: List[Optional[str]], token: Optional[str]) -> FloatArray:
    """Generate the one-hot encoding for the provided token in the provided vocabulary."""
    # print("Vocabulary:", vocabulary) # aesha testing
    embedding = np.zeros((len(vocabulary), 1))
    # print("Embedding:", embedding) # aesha testing
    # print("Token:", token) # aesha testing
    try:
        idx = vocabulary.index(token)
    except ValueError:
        idx = len(vocabulary) - 1
    embedding[idx, 0] = 1
    return embedding


def loss_fn(logp: float) -> float:
    """Compute loss to maximize probability."""
    return -logp


class Unigram(nn.Module):
    def __init__(self, V: int):
        super().__init__()

        # construct uniform initial s
        s0 = np.ones((V, 1))
        self.s = nn.Parameter(torch.tensor(s0.astype(float)))

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # convert s to proper distribution p
        logp = torch.nn.LogSoftmax(0)(self.s)

        # compute log probability of input
        return torch.sum(input, 1, keepdim=True).T @ logp


def gradient_descent_example():
    """Demonstrate gradient descent."""
    # generate vocabulary
    vocabulary = [chr(i + ord("a")) for i in range(26)] + [" ", None]

    # generate training document
    text = nltk.corpus.gutenberg.raw("austen-sense.txt").lower()

    # tokenize - split the document into a list of little strings
    tokens = [char for char in text]
    # print("tokens:", tokens)

    # generate one-hot encodings - a V-by-T array
    encodings = np.hstack([onehot(vocabulary, token) for token in tokens])

    # convert training data to PyTorch tensor
    x = torch.tensor(encodings.astype(float))

    # define model
    model = Unigram(len(vocabulary))

    # return #aesha testing
    # set number of iterations and learning rate
    num_iterations =  60 # SET THIS
    learning_rate =  0.1 # SET THIS

    # train model
    losses = []
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for _ in range(num_iterations):
        logp_pred = model(x)
        loss = loss_fn(logp_pred)
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()



    # display results
    counts = Counter(tokens)
    total = sum(counts.values())
    optimal_probs = np.array([counts.get(tok, 0) / total for tok in vocabulary]) # just get counts for each token in vocab / total counts 

    with torch.no_grad():
        log_probs = torch.nn.LogSoftmax(0)(model.s)
        model_probs = torch.exp(log_probs).numpy().flatten()
    x = np.arange(len(vocabulary))  # positions
    width = 0.35
    plt.figure(figsize=(14, 6))
    plt.bar(x - width/2, optimal_probs, width, label="Optimal Character Probabilities)")
    plt.bar(x + width/2, model_probs, width, label="Learned Character Probabilities")
    plt.xticks(x, vocabulary, rotation=90)
    plt.ylabel("Probability")
    plt.title("Token Probabilities: Learned vs Optimal")
    plt.legend()
    plt.tight_layout()
    plt.savefig("token_probs.png")
    plt.show()
    


    # the loss as a function of time/iteration - also include the minimum possible loss (based on the optimal probabilities)
    # get minimum possible loss based on optimal probabilities

    losses_per_char = [L / total for L in losses]

    min_loss = -  np.sum(optimal_probs[optimal_probs > 0] * np.log(optimal_probs[optimal_probs > 0]))
    print("Minimum Possible Loss:", min_loss)

    plt.figure(figsize=(10, 5))
    plt.plot(range(num_iterations), losses_per_char, label="Training Loss")
    plt.axhline(y=min_loss, color='r', linestyle='--', label="Minimum Possible Loss")
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("Training Loss over Iterations")
    plt.legend()
    plt.tight_layout()
    plt.savefig("training_loss_curve.png")
    plt.show()


    # raise RuntimeError("Remove this error and create visualizations.")  # DO THIS


if __name__ == "__main__":
    gradient_descent_example()


