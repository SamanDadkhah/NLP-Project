import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.probability import FreqDist
from heapq import nlargest

# Download NLTK resources
nltk.download('punkt')
nltk.download('stopwords')


# Function to tokenize text
def tokenize(text):
    return word_tokenize(text.lower())


# Function to remove stopwords
def remove_stopwords(words):
    stop_words = set(stopwords.words('english'))
    return [word for word in words if word not in stop_words]


# Function to compute frequency distribution of words
def compute_freq_dist(words):
    return FreqDist(words)


# Function to summarize a slice of text
def summarize(text, n_sentences=5):
    sentences = sent_tokenize(text)
    words = tokenize(text)
    words = remove_stopwords(words)
    freq_dist = compute_freq_dist(words)
    sentence_scores = {}

    for sentence in sentences:
        for word in tokenize(sentence):
            if word in freq_dist:
                if sentence not in sentence_scores:
                    sentence_scores[sentence] = freq_dist[word]
                else:
                    sentence_scores[sentence] += freq_dist[word]

    summary_sentences = nlargest(n_sentences, sentence_scores, key=sentence_scores.get)
    return ' '.join(summary_sentences)


# Function to compute the target length proportionally
def compute_target_length(doc1_len, doc2_len, max_tokens):
    total_len = doc1_len + doc2_len
    target_len_doc1 = int((doc1_len / total_len) * max_tokens)
    target_len_doc2 = max_tokens - target_len_doc1
    return target_len_doc1, target_len_doc2


# Function to summarize document hierarchically
def hierarchical_summarize(document, context_window=4000, n_sentences=5):
    sentences = sent_tokenize(document)
    summary = []

    while sentences:
        chunk = sentences[:context_window]
        chunk_text = ' '.join(chunk)
        chunk_summary = summarize(chunk_text, n_sentences=n_sentences)
        summary.append(chunk_summary)
        sentences = sentences[context_window:]

    summary_text = ' '.join(summary)

    if len(tokenize(summary_text)) > context_window:
        return hierarchical_summarize(summary_text, context_window, n_sentences=n_sentences)
    else:
        return summary_text


# Main function
def main(doc1, doc2, context_window=4000, n_sentences=5):
    doc1_len = len(tokenize(doc1))
    doc2_len = len(tokenize(doc2))

    target_len_doc1, target_len_doc2 = compute_target_length(doc1_len, doc2_len, context_window)

    summarized_doc1 = hierarchical_summarize(doc1, target_len_doc1, n_sentences)
    summarized_doc2 = hierarchical_summarize(doc2, target_len_doc2, n_sentences)

    print("Summarized Document 1:")
    print(summarized_doc1)
    print("\nSummarized Document 2:")
    print(summarized_doc2)


# Example usage with provided documents
doc1 = """
The quick brown fox jumps over the lazy dog. This famous sentence contains all the letters of the English alphabet. It is often used as a typing exercise or to test typewriters and keyboards. The quick brown fox is also a useful tool for designers to test fonts and layouts. Moreover, it has become a popular phrase in popular culture, appearing in movies, books, and other forms of media. The quick brown fox is not just a sentence, but a cultural icon that has stood the test of time.

Despite its simplicity, this sentence has a rich history. It is believed to have first appeared in the late 19th century. Since then, it has been used in various ways by typists, designers, and educators. The quick brown fox is also a favorite among linguists and language enthusiasts for its brevity and completeness. It serves as a reminder of the beauty and complexity of the English language.

In recent years, the sentence has gained renewed popularity thanks to the rise of digital media. It is now commonly used in software testing and development, as well as in online content creation. The quick brown fox continues to be a valuable resource for anyone involved in writing, design, or technology. Its enduring appeal is a testament to its versatility and charm.
"""

doc2 = """
Artificial intelligence (AI) has seen rapid advancements in recent years. These developments have transformed numerous industries, from healthcare to finance to transportation. AI technologies, such as machine learning and deep learning, have enabled computers to perform tasks that were once thought to be the exclusive domain of humans. This includes recognizing speech, understanding natural language, and making complex decisions.

The impact of AI on the job market has been significant. While it has created new opportunities in fields like data science and robotics, it has also led to the displacement of workers in traditional industries. As AI continues to evolve, it is crucial for policymakers and educators to address these challenges. Ensuring that the workforce is equipped with the skills needed to thrive in an AI-driven economy is essential.

AI is also playing a pivotal role in addressing some of the world's most pressing issues. For example, AI algorithms are being used to analyze large datasets to identify trends and patterns that can help combat climate change. In healthcare, AI is being used to develop personalized treatment plans and improve patient outcomes. The potential of AI to drive positive change is immense, but it must be carefully managed to avoid unintended consequences.

Ethical considerations are at the forefront of AI development. Issues such as bias, privacy, and transparency are critical to the responsible deployment of AI technologies. Researchers and developers are working to create AI systems that are fair, accountable, and transparent. By addressing these ethical concerns, we can ensure that AI benefits society as a whole.

The future of AI is full of possibilities. As we continue to push the boundaries of what is possible, it is important to keep in mind the broader implications of these technologies. AI has the potential to revolutionize the world, but it must be guided by principles that prioritize human well-being and ethical responsibility.
"""

main(doc1, doc2, n_sentences=3)
