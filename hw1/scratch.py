import random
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

    def probability_context_token(n, previous_context, token, alpha = 1.0):
#         print("length of corpus: ", len(corpus))
#         return None
        
        # if n = 1: unigram so just find count of that word in corpus, no context to look at
        if n == 1:
            token_prob = corpus.count(token)/len(corpus)
            return token_prob
        
        # idea: find probability of a given token occuring after the context in corpus
        # ex: p("dog" | "the") from "the dog chased the cat" ==> 1/2
        # find all words that follow our given context and their counts by count(context and token)/count(context)
        
        context_occurrences = 0
        token_occurrences = 0
        for i in range(len(corpus) - n):
            context = tuple(corpus[i:i+n-1])
            if context == previous_context:
                context_occurrences += 1
                next_token = corpus[i+n-1]
                if next_token == token:
                    token_occurrences += 1
        if token_occurrences > 0:
            # alpha would be 1.0 unless stupid backoff occurred, then gets mult by factor of 0.4
            prob = (token_occurrences/context_occurrences) * alpha
            return prob
        else:
            new_context = None
            if n > 1:
                new_context = previous_context[1:] # n gram drops so context must drop too
            return probability_context_token(n-1, new_context, token, 0.4)
               

    
    def predict_token(n, predictions, corpus, randomize, weight = 1.0):
        if n < 1:
            return None
        # only look at the last n-1 tokens in current sentence
        prev_tokens = tuple(predictions[ -(n-1):])
        print("previous token: ", prev_tokens)

        # build a probability distribution over the entire vocab i.e. each token in corpus 
        vocab_distribution = {}
        for token in corpus:
            prob = probability_context_token(n, prev_tokens, token)
            vocab_distribution[token] = prob
            
            print("token: ", token, "has probability ", prob)
     

        tokens = vocab_distribution.keys()
        probs = vocab_distribution.values()
        
        if randomize:
            # pick a token from random
            return random.choices(tokens, probs)[0]
    
        else:
            highest_prob = max(probs)
            # find the tokens that match the highest frequency 
            matches = [token for token, prob in vocab_distribution.items() if prob == highest_prob]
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
         

    print(predictions)
    return predictions

   
    
    
#     def get_vocab_distribution(n, previous_context):
#         # fixed vocab distribution only depends on the observed corpus
        
#         # get each set of n - 1 tokens in the corpus with possible next tokens
# #         vocab_distribution = {}
# #         for i in range(len(corpus) - n):
# #             context = tuple(corpus[i:i+n-1]) # context is each group of n-1 tokens
# #             next_token = corpus[i+n-1]
# #             # each context could have one or more possible next tokens
# #             if context not in vocab_distribution:
# #                 vocab_distribution[context] = [next_token]
# #             else:
# #                 vocab_distribution[context].append(next_token)
# #         return vocab_distribution

#         vocab_distribution = {}
#         context_occurrences = 0
#         # idea: find probability of every word occuring after the context
#         # find all words that follow our given context and their counts
#         for i in range(len(corpus) - n):
#             context = tuple(corpus[i:i+n-1])
#             if context == previous_context:
#                 context_occurrences += 1
#                 next_token = corpus[i+n-1]
#                 if next_token in vocab_distribution:
#                     vocab_distribution[next_token] += 1
#                 else:
#                     vocab_distribution[next_token] = 1
        
#         # count of every word after context / num times context appeared
#         prob_distribution = {token: count / context_occurrences for token, count in vocab_distribution.items()}
#         # now all the words that did not appear need valid probabilities via stupid backoff?
#         for token in corpus:
#             if token not in prob_distribution:
#                 return 
