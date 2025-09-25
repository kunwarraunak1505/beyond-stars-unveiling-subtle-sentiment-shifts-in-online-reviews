import pandas as pd
import numpy as np
import nltk
from textblob import TextBlob
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Download necessary NLTK data (only needs to be done once)
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('vader_lexicon')


# Sample synthetic review data (replace with your actual data)
data = {
    'review_id': [1, 1, 1, 2, 2, 2],
    'timestamp': ['2024-01-15', '2024-01-20', '2024-01-25', '2024-02-10', '2024-02-18', '2024-02-25'],
    'review_text': [
        "The product was okay, nothing special.",
        "It's starting to grow on me.  Better than I initially thought.",
        "I'm really enjoying this product now! Highly recommend.",
        "Disappointing.  Didn't work as advertised.",
        "Still not impressed.  Waste of money.",
        "I'm requesting a refund.  Absolutely terrible."
    ]
}

df = pd.DataFrame(data)

# Sentiment analysis using TextBlob and VADER
analyzer = SentimentIntensityAnalyzer()

def analyze_sentiment(text):
    textblob_score = TextBlob(text).sentiment.polarity
    vader_score = analyzer.polarity_scores(text)['compound']
    return textblob_score, vader_score

df[['textblob_polarity', 'vader_compound']] = df['review_text'].apply(lambda x: pd.Series(analyze_sentiment(x)))


# Analyze sentiment shifts within reviews
def analyze_shift(group):
    if len(group) > 1:
        polarities = group['vader_compound'].tolist()
        shifts = np.diff(polarities)
        return shifts.tolist()
    else:
        return []

df['sentiment_shifts'] = df.groupby('review_id')['vader_compound'].apply(analyze_shift).reset_index(level=0, drop=True)

#Further analysis and visualization can be added here (e.g., plotting sentiment changes over time)

print(df)