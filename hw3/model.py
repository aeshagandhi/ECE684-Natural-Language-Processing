import nltk
from viterbi import viterbi
import numpy as np

# if nltk.download fails, try this:
# in terminal, run: /Applications/Python\ 3.9/Install\ Certificates.command
# then restart vscode and run file again

"""
The universal tag set consists of the following 12 tags (got from nltk documentation: https://www.nltk.org/book/ch05.html)
ADJ	adjective	new, good, high, special, big, local
ADP	adposition	on, of, at, with, by, into, under
ADV	adverb	really, already, still, early, now
CONJ	conjunction	and, or, but, if, while, although
DET	determiner, article	the, a, some, most, every, no, which
NOUN	noun	year, home, costs, time, Africa
NUM	numeral	twenty-four, fourth, 1991, 14:24
PRT	particle	at, on, out, over per, that, up, with
PRON	pronoun	he, their, her, its, my, I, us
VERB	verb	is, say, told, given, playing, would
.	punctuation marks	. , ; !
X	other	ersatz, esprit, dunno, gr8, univeristy
"""


tags = ['ADJ', 'ADP', 'ADV', 'CONJ', 'DET', 'NOUN', 'NUM', 'PRT', 'PRON', 'VERB', '.', 'X']
state_to_idx = {tag: i for i, tag in enumerate(tags)}
idx_to_state = {i: tag for tag, i in state_to_idx.items()}

def run_model():
    nltk.download('brown')
    nltk.download('universal_tagset')

    # train on first 10k tagged sentences
    tagged_sentences = nltk.corpus.brown.tagged_sents(tagset='universal')[:10000]



    vocab = get_vocab(tagged_sentences)
    # print('is face-to-face in vocab?', 'face-to-face' in vocab)
    obs_to_idx = {word: j for j, word in enumerate(sorted(vocab))}
    idx_to_obs = {j: word for word, j in obs_to_idx.items()}
    # print(tagged_sents)
    pi = initial_distribution(tagged_sentences)
    A = transition_matrix(tagged_sentences)
    B = observation_matrix(tagged_sentences, vocab, obs_to_idx, idx_to_obs)


    # Using the provided Viterbi implementation, infer the sequence of states for sentences 10150-10152 of the Brown corpus:
    test_sentences = nltk.corpus.brown.tagged_sents(tagset='universal')[10150:10153]
    for test_sentence in test_sentences:
        # don't use the true tags, just the words
        words = [word.lower() for word, tag in test_sentence]
        true_tags = [tag for word, tag in test_sentence]
        observations = [obs_to_idx.get(word, obs_to_idx["UNK"]) for word in words] # default to UNK if word not in vocab
         # now use viterbi to infer sequence of states
        sequence, prob = viterbi(observations, np.array(pi), A, B)
        # viterbi returns array of index ints representing the most likely state sequence and probability of most likely state sequence
        # convert sequence to POS tags
        pos_tags = [idx_to_state[idx] for idx in sequence]

        # now compare to correct tags
        print("********\n")

        print("Sentence:", " ".join(words))
        print("True tags:", true_tags)
        print("Predicted tags:", pos_tags)
        print("Match:", true_tags == pos_tags)


   



def initial_distribution(tagged_sentences):
    

    """
    Idea: P(pos tag being first in sentence) = (# sentences starting with pos tag) / (total # sentences)
	Return: pi: A length-Q numpy array of floats representing initial state probabilities.

    """
    # pi: np.ndarray[tuple[int], np.dtype[np.float64]]
    Q = len(tags) # number of unique tags should be 121 for universal tagset
    counts = np.zeros(Q)

    for sentence in tagged_sentences:
        tag = sentence[0][1] # example: ('The', 'DET') extract DET
        # extract index of tag from mapping
        idx = state_to_idx[tag]
        counts[idx] += 1
    
    num_sents = len(tagged_sentences) # 10,000
    # add one smoothing (count + 1) / (num_sents + Q) 
    pi = (counts + 1)/(num_sents + Q)
    # assert sum to 1
    assert np.isclose(sum(pi), 1.0), f"Pi does not sum to 1"
    return pi

def transition_matrix(tagged_sents):
    """
    Returns A: A Q-by-Q numpy array of floats representing state transition probabilities.
    """
    #  A: np.ndarray[tuple[int, int], np.dtype[np.float64]

    # matrix of probs from tag i to tag j
    # get counts of each (tag i, tag j) pair
    # then divide each count by summing over # times tag i appears (i.e. row sum)

    Q = len(tags)
    counts = np.zeros((Q, Q)) 
    for sentence in tagged_sents:
        for i in range(len(sentence) - 1):
            tag_i = sentence[i][1]
            tag_j = sentence[i + 1][1]
            idx_i = state_to_idx[tag_i]
            idx_j = state_to_idx[tag_j]
            counts[idx_i][idx_j] += 1

    A = np.zeros((Q, Q))
    for i in range(Q): 
        # go row by row and normalize by # times tag i appears, adding one smoothing
        tag_i_count = np.sum(counts[i])
        numerator = counts[i] + 1
        denominator = tag_i_count + Q # notice if row sum is 0 , this is just uniform distribution since we divide by # of states
        A[i] = numerator / denominator
    

    # sanity check: remove later
    row_sums = A.sum(axis=1)
    # allow tiny floating-point error 
    assert np.allclose(row_sums, 1.0, atol=1e-8), f"Row sums not 1"


    return A

def get_vocab(tagged_sents):
    vocab = set()
    for sentence in tagged_sents:
        for word, tag in sentence:
            vocab.add(word.lower())
    vocab.add("UNK") 


    return vocab


def observation_matrix(tagged_sents, vocab, obs_to_idx, idx_to_obs): 
    """
    Returns a Q-by-V numpy array of floats representing emission probabilities.
    """
    #B: np.ndarray[tuple[int, int], np.dtype[np.float64]]


    Q = len(tags)
    V = len(vocab)

    # count how often each word appears for each tag 
    # P ( word | tag ) = (# times word appears with tag) / (# times tag appears)

    counts = np.zeros((Q, V))
     # counts[i][j] = # times tag i appears with word j
    for sentence in tagged_sents:
        # get word tag pairs
        for word, tag in sentence:
            # get index of tag
            i = state_to_idx[tag]
            # get index of word
            j = obs_to_idx[word.lower()]
            counts[i, j] += 1

    B = np.zeros((Q, V))
    # now divide each count by # times tag appears which is just the row sum since each row is a tag and each col is a word 
    for i in range(Q):
        tag_count = np.sum(counts[i])
        # add one smoothing: count(word, tag) + 1 / (tag_count + V)
        numerator = counts[i] + 1 
        denominator = tag_count + V 
        B[i] = numerator / denominator

    assert np.allclose(B.sum(axis=1), 1.0, atol=1e-8), "Rows of B do not sum to 1"


     # some analysis to understand the results
    word = "coming"
    i = state_to_idx["VERB"]
    k= state_to_idx["NOUN"]
    j = obs_to_idx[word]
    print("Count of coming as verb:", counts[i, j])
    print("Count in coming as noun:", counts[i, k])


    word = "another"
    i = state_to_idx["DET"]
    k= state_to_idx["NOUN"]
    j = obs_to_idx[word]
    print("Count of another as DET:", counts[i, j])
    print("Count in another as NOUN:", counts[i, k])
    

    return B 


    

if __name__ == "__main__":
    run_model()   
