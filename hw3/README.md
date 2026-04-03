Output for sequence of states inferred from sentences 10150-10152:

Sentence: those coming from other denominations will welcome the opportunity to become informed .
True tags: ['DET', 'VERB', 'ADP', 'ADJ', 'NOUN', 'VERB', 'VERB', 'DET', 'NOUN', 'PRT', 'VERB', 'VERB', '.']
Predicted tags: ['DET', 'NOUN', 'ADP', 'ADJ', 'NOUN', 'VERB', 'VERB', 'DET', 'NOUN', 'PRT', 'VERB', 'VERB', '.']
Match: False
********

Sentence: the preparatory class is an introductory face-to-face group in which new members become acquainted with one another .
True tags: ['DET', 'ADJ', 'NOUN', 'VERB', 'DET', 'ADJ', 'ADJ', 'NOUN', 'ADP', 'DET', 'ADJ', 'NOUN', 'VERB', 'VERB', 'ADP', 'NUM', 'DET', '.']
Predicted tags: ['DET', 'ADJ', 'NOUN', 'VERB', 'DET', 'ADJ', 'NOUN', 'NOUN', 'ADP', 'DET', 'ADJ', 'NOUN', 'VERB', 'VERB', 'ADP', 'NUM', 'NOUN', '.']
Match: False
********

Sentence: it provides a natural transition into the life of the local church and its organizations .
True tags: ['PRON', 'VERB', 'DET', 'ADJ', 'NOUN', 'ADP', 'DET', 'NOUN', 'ADP', 'DET', 'ADJ', 'NOUN', 'CONJ', 'DET', 'NOUN', '.']
Predicted tags: ['PRON', 'VERB', 'DET', 'ADJ', 'NOUN', 'ADP', 'DET', 'NOUN', 'ADP', 'DET', 'ADJ', 'NOUN', 'CONJ', 'DET', 'NOUN', '.']
Match: True

*****************************


My POS tagger produces correct tags when words and tag sequences were well represented in the training data, as seen in the third test sentence where the prediction matched perfectly. However, it sometimes misclassifies ambiguous words (like labeling “coming” as NOUN instead of VERB, or “introductory” as NOUN instead of ADJ). 


The first two sentences did not have perfect matches in the POS tags. The first sentence was "those coming from other denominations will welcome the opportunity to become informed ." The second sentence was "the preparatory class is an introductory face-to-face group in which new members become acquainted with one another ."

For example, in the "coming" error where it was labeled as NOUN instead of VERB, I checked the training data and noticed "coming" was never labeled as NOUN, and was always VERB in the observation matrix (emission probability with smoothing was very small). Yet, when looking at transition probabilities, DET --> NOUN is much more comman than DET --> VERB, and since the model's viterbi algorithm weighs both transitions and emissions, the transition probability likely overpowered the the emission evidence which could have caused the incorrect tag.

In the second sentence, the error came from the word “another”, which the tagger predicted as NOUN instead of DET. This happened probably because “another” is highly ambiguous and in training, it often appears in the transition DET → NOUN, so the model is biased toward labeling it as a noun. In the test sentence, however, it functions as a det in the phrase “with one another”. This is an example of how the HMM can fail when it relies on local transitions. This sentence also had an error for mislabeling 'face-to-face' as 'NOUN' instead of 'ADJ' which could happen since 'face-to-face' does not exist in the vocabulary and gets the 'UNK' tag in training. Since nouns are frequent in generall, the emission probabilities might have influenced it to be labeled as noun, and since transitions for ADJ-NOUN are probably more comman than ADJ-ADJ.

The third test sentence (“it provides a natural transition into the life …”) was predicted correctly because the words and their tag patterns were common in training, and the emission and transition probabilities aligned with the true labels.

This shows that the HMM model can produce incorrect tags when there is word ambiguity/rare observations, since with smoothing the tag can still have a non zero probability which could mislead our model. Also our model only considers the previous tag (i.e. first order Markov assumption) so the context of our predictions is local and relies only on local emissions and transition probabilities (also from limited training data).