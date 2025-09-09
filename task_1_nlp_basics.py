from time import sleep

import requests
import re
import nltk
import spacy
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Download necessary NLTK data files
nltk.download('stopwords')
nltk.download('wordnet')
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Initialize spaCy (make sure to install the model: python -m spacy download en_core_web_sm)
nlp = spacy.load('en_core_web_sm')


# Function to fetch data from Wikipedia
def fetch_wikipedia_article(title):
    url = f"https://en.wikipedia.org/w/api.php?action=query&prop=extracts&format=json&titles={title}"
    response = requests.get(url).json()
    page = next(iter(response['query']['pages'].values()))
    sleep(30)
    return page['extract'] if 'extract' in page else ''


# List of example geographic and non-geographic articles
geographic_articles = [
    'New_York_City', 'Mount_Everest', 'Amazon_Rainforest', 'Sahara', 'Sydney', 'Himalayas',
    'Nile_River', 'Great_Barrier_Reef', 'Alps', 'Grand_Canyon', 'Tokyo', 'London', 'Paris',
    'Antarctica', 'Siberia', 'Gobi_Desert', 'Andes', 'Rocky_Mountains', 'Mediterranean_Sea',
    'Caribbean', 'Himalayan_Mountains', 'Great_Wall_of_China', 'Niagara_Falls', 'Lake_Baikal',
    'Galapagos_Islands', 'Kalahari_Desert', 'Patagonia', 'Scandinavia', 'Iceland',
    'Greenland', 'Machu_Picchu', 'Great_Pyramid_of_Giza', 'Victoria_Falls', 'Yellowstone_National_Park',
    'Amazon_River', 'Eiffel_Tower', 'Yosemite_National_Park', 'Mount_Kilimanjaro', 'Great_Ocean_Road'
]
non_geographic_articles = [
    'Python_(programming_language)', 'Albert_Einstein', 'Global_warming', 'Quantum_computing',
    'Blockchain', 'Machine_learning', 'Artificial_intelligence', 'Climate_change',
    'Space_exploration', 'DNA', 'Photosynthesis', 'Theory_of_relativity', 'Vaccination',
    'Internet', 'World_War_II', 'French_Revolution', 'Industrial_Revolution',
    'Shakespeare', 'Mozart', 'Theory_of_evolution', 'Black_hole', 'Big_Bang', 'Nanotechnology',
    'Genetic_engineering', 'Renewable_energy', 'Nuclear_power', 'Cryptocurrency', 'Cybersecurity',
    'Philosophy', 'Economics', 'Psychology', 'Sociology', 'Linguistics', 'Political_science',
    'Artificial_intelligence', 'Climate_change', 'History_of_science', 'Philosophy_of_science',
    'Robotics', 'Mathematics', 'Computer_science', 'Machine_translation', 'Neural_network', 'Deep_learning'
]

# Fetch data
geographic_texts = [fetch_wikipedia_article(title) for title in geographic_articles]
non_geographic_texts = [fetch_wikipedia_article(title) for title in non_geographic_articles]

# Labels
texts = geographic_texts + non_geographic_texts
labels = ['geographic'] * len(geographic_texts) + ['non-geographic'] * len(non_geographic_texts)


# Preprocessing function
def preprocess_text(text):
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    # Lowercase
    text = text.lower()
    # Tokenization with spaCy
    doc = nlp(text)
    tokens = [token.text for token in doc]
    # Remove stop words
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word.isalpha() and word not in stop_words]
    # Stemming
    stemmer = PorterStemmer()
    tokens = [stemmer.stem(word) for word in tokens]
    # Lemmatization
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return ' '.join(tokens)


# Preprocess all texts
processed_texts = [preprocess_text(text) for text in texts]

# Feature extraction
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(processed_texts)
y = labels

# Print the shapes to debug
print(f"Feature matrix shape: {X.shape}")
print(f"Labels distribution: {y.count('geographic')} geographic, {y.count('non-geographic')} non-geographic")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Train Naive Bayes classifier
nb_classifier = MultinomialNB()
nb_classifier.fit(X_train, y_train)
nb_predictions = nb_classifier.predict(X_test)

# Train Logistic Regression classifier
lr_classifier = LogisticRegression(max_iter=1000)
lr_classifier.fit(X_train, y_train)
lr_predictions = lr_classifier.predict(X_test)


# Evaluation function
def evaluate_model(predictions, y_test):
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, pos_label='geographic', zero_division=1)
    recall = recall_score(y_test, predictions, pos_label='geographic', zero_division=1)
    f1 = f1_score(y_test, predictions, pos_label='geographic', zero_division=1)
    return accuracy, precision, recall, f1


# Evaluate Naive Bayes model
nb_accuracy, nb_precision, nb_recall, nb_f1 = evaluate_model(nb_predictions, y_test)
print(f"Naive Bayes Model: Accuracy={nb_accuracy}, Precision={nb_precision}, Recall={nb_recall}, F1-Score={nb_f1}")

# Evaluate Logistic Regression model
lr_accuracy, lr_precision, lr_recall, lr_f1 = evaluate_model(lr_predictions, y_test)
print(
    f"Logistic Regression Model: Accuracy={lr_accuracy}, Precision={lr_precision}, Recall={lr_recall}, F1-Score={lr_f1}")
