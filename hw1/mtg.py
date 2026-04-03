import random
from collections import Counter

import csv
import nltk

def finish_sentence(sentence, n, corpus, randomize = False):
    """
    Input:
    . a sentence [tuple of tokens] that we're trying to build on,
    . n [int], the length of n-grams to use for prediction, and
    . a source corpus [tuple of tokens]
    . a flag indicating whether the process should be randomize [bool]
    
    Output: returns an extended sentence until the first ., ?, or ! is found OR until it has 10 total tokens.
    
    If the input flag randomize is false, the text generator should be deterministic. Choose at each step the
    single most probable next token. When multiple tokens are equally probable, choose the one that is first
    alphabetically.
    If randomize is true, draw the next word randomly from the appropriate distribution.
    Use stupid backoff ( ) and no smoothing.
    """
#     print(sentence)
#     print(n)
    
    def get_vocab_distribution(n):
        # fixed vocab distribution only depends on the observed corpus
        
        # get each set of n - 1 tokens in the corpus with possible next tokens
        vocab_distribution = {}
        for i in range(len(corpus) - n):
            context = tuple(corpus[i:i+n-1]) # context is each group of n-1 tokens
            next_token = corpus[i+n-1]
            # each context could have one or more possible next tokens
            if context not in vocab_distribution:
                vocab_distribution[context] = [next_token]
            else:
                vocab_distribution[context].append(next_token)
        return vocab_distribution
            

    
    
    def predict_token(n, predictions, corpus, randomize, weight = 1.0):
        if n < 1:
            return None
        # only look at the last n-1 tokens in current sentence
        prev_tokens = tuple(predictions[ -(n-1):])

        # get the entire vocabulary 
        vocab_distribution = get_vocab_distribution(n)
        
        if n == 1:
            # for a unigram get the raw counts of every token in corpus
            # not looking at any previous token in our sentence, just predict 
            all_counts = Counter(corpus)
            
            if randomize:
                total = len(corpus)
                probs = [weight * freq / total for freq in list(all_counts.values())]
                return random.choices(list(all_counts.keys()), probs)[0]
                
                
            else:
                scaled_counts = {token: freq * weight for token,  freq in all_counts.items()}
                highest_freq = max(scaled_counts.values())
                # find the tokens that match the highest frequency 
                matches = [token for token, freq in all_counts.items() if freq == highest_freq]
                return min(matches)
            
        
        
        
        # get possible words given the last n-1 words predicted
        possible_tokens = vocab_distribution.get(prev_tokens, None)
       
        # if no tokens found in corpus for a given n gram, do stupid backoff for getting a prediction
        if not possible_tokens:
            # stupid backoff - no tokens found for this n gram, so do n-1 
            return predict_token(n-1, predictions, corpus, randomize, weight * 0.4)

        
        counts = Counter(possible_tokens)
   

        if randomize:
            # pick a token from random
            tokens, frequencies = zip(*counts.items())
            total = sum(frequencies)
            # scale the weights, before any backoff weight is 1.0 
            probs = [freq * weight / total for freq in frequencies]
            return random.choices(tokens, probs)[0]
    
        else:
            # get the frequencies of each token we found

            scaled_counts = {token: freq * weight for token,  freq in counts.items()}
            highest_freq = max(scaled_counts.values())
            # find the tokens that match the highest frequency 
            matches = [token for token, freq in scaled_counts.items() if freq == highest_freq]
            # sort ties alphabetically
            return min(matches)
            

            
    
    punctuation = [".", "?", "!"]
    
    predictions = sentence.copy()
    
    continue_prediction = True
    m = n - 1 # look at the last n - 1 tokens
    
    while continue_prediction:
        token = predict_token(n, predictions, corpus, randomize)
#         print("token: ", token)
        if token is None:
            continue_prediction = False
            break
        
        predictions.append(token)
        if (token in punctuation) or (len(predictions) == 10):
            # done predicting 
            continue_prediction = False
            break
         

    #print(predictions)
    return predictions

   
    
def test_generator():
    """Test Markov text generator."""
    corpus = tuple(
        nltk.word_tokenize(nltk.corpus.gutenberg.raw("austen-sense.txt").lower())
    )

    
    print("**** testing given example: stochastic")
    sentence = ["she", "was", "not"]
    n = 3
    words = finish_sentence(
                sentence,
                n,
                corpus,
                randomize=True)
    print(f"output with n = {n}: {' '.join(words)}")
    
    print("**** testing given example: deterministic")
    sentence = ["she", "was", "not"]
    n = 3
    words = finish_sentence(
                sentence,
                n,
                corpus,
                randomize=False)
    print(f"output with n = {n}: {' '.join(words)}")
    
    print("-----------------------------------------")
    
    sentences = [["the", "bird", "sat", "on"], ["say", "hello", "to"], ["how", "can"], ["what", "time", "are", "you", "going"], ["to", "speak", "or", "to", "not"], ["goodbye", "to", "the", "fox"]]
    n_values = [2,3,4,5]
   

    
    
    print("**** stochastic approach ****")
    for sentence in sentences:
        print("\n")
        print(f"input: {sentence}")
        for n in n_values:
            words = finish_sentence(
                sentence,
                n,
                corpus,
                randomize=True)
            
            print(f"output with n = {n}: {' '.join(words)}")

            
    print("\n ****** deterministic approach *******")
    for sentence in sentences:
        print("\n")
        print(f"input: {sentence}")
        for n in n_values:
            words = finish_sentence(
                sentence,
                n,
                corpus,
                randomize=False)
            print(f"output with n = {n}: {' '.join(words)}")



if __name__ == "__main__":
    test_generator()