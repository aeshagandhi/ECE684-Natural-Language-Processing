Modeling Assumptions
1. A misspelled word only differs from the correct word by at most one edit (insert, deletion, substitution, or transposition). We don't consider edits of 2 or more away from the word.
2. No smoothing is applied for probabilities, i.e. if a count of a word is missing the probability is zero. However, this can overly penalize rare words.
3. The prior model for P(word) is informed by the unigram model. This assumes that more frequent words in general are more likely. 
4. Sentence level semantics are not considered, so we assume the edits are independent of the broader context within the sentence. We are only correcting the noisy word. 
5. Transpositions are considered 2 edits: an addition and deletion. For this assignment we only consider edits of at most one away from the noisy word, so we do not consider transposition edits when generating candidate words. 
6. I am accounting for the input possibly being an error even if it exists in the word corpus. Then even if a word exists we find the most probable word if it could be a typo.



Scenarios when the spelling corrector may do well
1. **Single-character errors:**  
   - Example: `"spelping"` → `"spelling"`  
   - The corrector is designed to handle single insertions, deletions, substitutions, or transpositions, so common typos are fixed well.

2. **Common misspellings:**  
   - Example: `"definitelyp"` → `"definitely"`  
   - If the correct word is frequent and the error matches a common pattern, the model will assign a high probability to the correction.


Scenarios when the spelling corrector may do poorly
1. **Multiple errors in a word:**  
   - Example: `"enviromentt"` (should be `"environment"`)  
   - Only candidates one edit away are considered, so words with two or more mistakes are not corrected at all.

2. **Rare words or proper nouns:**  
   - Example: `"obma"` (should be `"obama"`, but if `"obama"` is rare or missing in the frequency list then it instead corrects it to `"bma"`)  
   - If the correct word is rare or absent from the frequency list, the prior probability is low or zero, so the corrector may not even suggest it.

3. **Context-dependent corrections (homophones):**  
   - Example: `"weather"` vs `"whether"`  
   - If someone types `"wether"` when they mean `"weather"`, the corrector cannot distinguish which word is intended without sentence context, since both are valid words and homophones.  


Why it makes poor decisions
- **Limited to single edits:** Multiple errors are not handled.
- **No smoothing:** Rare words are penalized or ignored if missing from the frequency list.
- **No context awareness:** The corrector cannot use surrounding words to resolve ambiguity.

Suggestions for improvement
1. Consider candidates up to two edits away to handle more complex misspellings. This could also allow for accounting transpositions if we consider them as 2 edits: an addition and deletion.
2. Apply smoothing to probabilities so rare words are not unfairly penalized.
3. Use a larger or more comprehensive frequency list to cover more words, especially for domain specific words such as medical/scientific domains.
4. Use a language model or n-gram context to account for sentence context.
