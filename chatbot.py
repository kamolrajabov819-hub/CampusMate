import pandas as pd
import nltk
import numpy as np
import time
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

class AdvancedCampusMate:
    def __init__(self, dataset_path):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.vectorizer = TfidfVectorizer()
        
        self.greetings = ["hello", "hi", "hey", "greetings", "good morning", "good afternoon", "what's up"]
        self.goodbyes = ["bye", "goodbye", "exit", "quit", "see ya", "cya"]
        
        self.load_and_train_data(dataset_path)

    def load_and_train_data(self, dataset_path):
        try:
            self.df = pd.read_csv(dataset_path)
            self.questions = self.df['question'].astype(str).tolist()
            self.answers = self.df['answer'].astype(str).tolist()
        except FileNotFoundError:
            print(f"\n[ERROR] Could not find '{dataset_path}'. Please ensure the file exists.\n")
            exit()

        print("Initializing NLP Pipeline and training model...")
        self.processed_questions = [self.preprocess_text(q) for q in self.questions]
        self.tfidf_matrix = self.vectorizer.fit_transform(self.processed_questions)
        print("Model trained successfully on", len(self.questions), "FAQ pairs.")

    def preprocess_text(self, text):
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        tokens = word_tokenize(text)
        
        clean_tokens = [
            self.lemmatizer.lemmatize(word) 
            for word in tokens 
            if word not in self.stop_words
        ]
        
        return " ".join(clean_tokens)

    def check_intents(self, user_input):
        clean_input = user_input.lower().strip()
        
        if clean_input in self.greetings:
            return "Hello there! I am CampusMate. How can I help you with university life today?"
        if clean_input in self.goodbyes:
            return "Goodbye! Have a great semester!"
            
        return None

    def get_response(self, user_input, threshold=0.25):
        intent_response = self.check_intents(user_input)
        if intent_response:
            return intent_response

        processed_input = self.preprocess_text(user_input)
        
        if not processed_input:
            return "Could you please rephrase your question using more descriptive words?"

        input_vector = self.vectorizer.transform([processed_input])
        similarities = cosine_similarity(input_vector, self.tfidf_matrix)

        best_match_idx = np.argmax(similarities)
        best_match_score = similarities[0][best_match_idx]

        if best_match_score >= threshold:
            return self.answers[best_match_idx]
        else:
            return ("I'm not entirely sure about that. "
                    "Could you try phrasing it differently, or contact the Student Helpdesk?")

def simulate_typing(text, delay=0.015):
    for char in text:
        print(char, end='', flush=True)
        time.sleep(delay)
    print()

def main():
    print("\n" + "="*60)
    chatbot = AdvancedCampusMate('faq_dataset.csv')
    print("="*60 + "\n")
    
    simulate_typing("CampusMate: Welcome to the Zhejiang University of Technology! I can answer questions about:")
    simulate_typing("   - Library & Dormitories")
    simulate_typing("   - Cafeteria & Meal Plans")
    simulate_typing("   - Registration & Academics")
    simulate_typing("   - Parking, WiFi, & Student Life")
    print("\n(Type 'exit' or 'quit' to leave the chat)\n")

    while True:
        user_input = input("You: ")
        
        if user_input.lower() in ['exit', 'quit']:
            print("\nCampusMate: Thanks for chatting! Best of luck with your studies.\n")
            break
            
        if not user_input.strip():
            continue

        response = chatbot.get_response(user_input)
        
        print("CampusMate: ", end='')
        simulate_typing(response)
        print()

if __name__ == "__main__":
    main()