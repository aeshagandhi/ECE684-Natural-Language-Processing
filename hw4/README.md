Unigram Pytorch Model:

## Model Description

This neural network is essentially learning the probability distribution of individual character tokens from the Jane Austen Sense and Sensibility (austen-sense.txt). The unigram model is  learning how likely the model believes each individual character would appear in the training text, instead of counting directly, it uses gradient descent to do so.

The input of the learned function is the vocabulary which in our example, contains all characters for a-z in addition to space and None.
The training text is Jane Austen's Sense and Sensibility, which is converted to lowercase. 
Then each character is converted into an one hot encoded vector based on the vocabulary. So if the vocabulary is 27 characters total, then the one hot embedding is of shape (27, # of characters in corpus) since there a vector for each character.
The unigram model parameter starts as a vector of all ones which represents the initial value for each character in the vocabulary. So the shape of the neural network parameter is the (size of the vocab, 1). Then through the forward pass the log probabilities over the vocabulary are computed using softmax to get a valid probability distribution which is the log likelihood of the text from this model. Essentially, we are getting the log probability of a sequence of one hot encoded characters based on this unigram model. Then in training, the negative log likelihood is trying to be minimized (same as maximizing log likelihood) of the observed characters. We use gradient descent to iteratively update the learnable parameter to learn the log probability distribution over characters. 

Matrix multiplication of the one-hot vectors input with logp, resulting in the log-likelihood of the text under the current model.


## Visualizations
Based on the plots of the final token probabilities, we see the unigram model successfully learned a probability distribution over the characters as it closely matches the empirical distribution from Jane Austen's Sense and Sensibility. The learned probabilities (orange) and optimal probabilities (blue) very closely align and nearly overlap for some characters such as a, d, and i, which are common characters. 
![PLOT 1](token_probs.png)

In the loss curve, we see the model converges steadily, as the avg neg log likelihood per character decreases from 3.3 to 2.9 in 60 iterations. The minimum possible loss (red line) is 2.74, which represents the entropy of the true distribution. Our model gets closer to this line but does not reach it, which would require more iterations potentially or different learning rate. Using 60 iterations and learning rate of 0.1 was successful in getting reasonably good results while trying to avoid overfitting.
![PLOT 2](training_loss_curve.png)
## Turning into Document Classification
Our current model twork is an unigram model which estimates the p(character c) for every character c for a corpus. To turn this into document classification (such as predicting the author of a text), we want document level features, i.e. represent the whole document rather than a one hot encoding for each character. We want each document to be one training example. This could be done by getting bag of words (or bag of characters) by summing up the one hot encodings over the document (using counts and normalized frequencies), or using TF IDF. Thse vectors would be the input to our classifier. Then we could use a discriminative approach to perform softmax regression, by feeding these document vectors into a linear classifier and training with cross entropy loss (rather than neg log likelihood) to tell us how well the model's predictions match the true author labels, using gradient descent to adjust the weights. In addition, techniques like regularization could be applied to prevent overfitting for high dimensional vocabularies.