import pandas as pd
import re
import string
from collections import defaultdict

# Initialize sentiment analyzer with default values first
sia = None
stopwords = set()

try:
    import nltk
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    
    # Download necessary NLTK data
    print("Downloading NLTK resources...")
    nltk.download('punkt', quiet=True)
    nltk.download('vader_lexicon', quiet=True)
    nltk.download('stopwords', quiet=True)
    
    # Initialize proper sentiment analyzer
    sia = SentimentIntensityAnalyzer()
    stopwords = set(nltk.corpus.stopwords.words('english'))
    print("NLTK resources loaded successfully")
except Exception as e:
    print(f"Warning: NLTK initialization error: {e}")
    # If NLTK fails, we'll use a simpler approach
    # We'll define a minimal sentiment analyzer as fallback
    
    class SimpleSentimentAnalyzer:
        def polarity_scores(self, text):
            # Simple polarity based on positive/negative word count
            positive_words = ['good', 'great', 'excellent', 'amazing', 'perfect', 'love', 'best']
            negative_words = ['bad', 'poor', 'terrible', 'awful', 'worst', 'hate', 'disappointing']
            
            text_lower = text.lower()
            pos_count = sum(1 for word in positive_words if word in text_lower)
            neg_count = sum(1 for word in negative_words if word in text_lower)
            
            total = pos_count + neg_count
            if total == 0:
                return {'compound': 0, 'pos': 0.5, 'neg': 0.5, 'neu': 0}
                
            pos_score = pos_count / (pos_count + neg_count) if (pos_count + neg_count) > 0 else 0.5
            neg_score = neg_count / (pos_count + neg_count) if (pos_count + neg_count) > 0 else 0.5
            compound = (pos_score - neg_score)  # Between -1 and 1
            
            return {'compound': compound, 'pos': pos_score, 'neg': neg_score, 'neu': 0}
    
    # Use our simple sentiment analyzer as fallback
    sia = SimpleSentimentAnalyzer()


def clean_text(text):
    """
    Clean the review text by removing punctuation, numbers, and stopwords
    """
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def analyze_sentiment(review):
    """
    Analyze sentiment of a review using VADER
    """
    if not isinstance(review, str) or review == "":
        return {'compound': 0, 'pos': 0, 'neu': 0, 'neg': 0}
    
    sentiment = sia.polarity_scores(review)
    return sentiment


def get_feature_sentiments(review):
    """
    Extract feature-based sentiments from a review
    """
    if not isinstance(review, str) or review == "":
        return {}
    
    features = {
        'camera': r'\b(camera|photo|picture|image|selfie|video)\b',
        'battery': r'\b(battery|charge|charging|power|life)\b',
        'performance': r'\b(performance|speed|fast|slow|lag|processor|smooth)\b',
        'display': r'\b(display|screen|resolution|bright|color|touch)\b',
        'build_quality': r'\b(build|quality|material|design|look|feel|durability)\b',
        'value': r'\b(price|value|worth|money|expensive|cheap|cost)\b'
    }
    
    results = {}
    
    # Always use the reliable split method for consistent behavior
    # Split by sentence ending punctuation - properly handles reviews with multiple sentences
    sentences = [s.strip() for s in re.split(r'[.!?]+', review) if s.strip()]
    if not sentences:  # If splitting produced no sentences, treat the whole review as one sentence
        sentences = [review] if review.strip() else []
    
    for feature, pattern in features.items():
        feature_sentences = []
        for sentence in sentences:
            if re.search(pattern, sentence.lower()):
                feature_sentences.append(sentence)
        
        if feature_sentences:
            combined_text = ' '.join(feature_sentences)
            sentiment = analyze_sentiment(combined_text)
            results[feature] = sentiment['compound']
        else:
            results[feature] = None
    
    return results


def analyze_reviews(combined_df):
    """
    Analyze all reviews and generate sentiment data
    """
    # Create a copy to avoid modifying the original dataframe
    df = combined_df.copy()
    
    # Clean reviews and analyze overall sentiment
    df['Clean_Review'] = df['Reviews'].apply(clean_text)
    df['Sentiment'] = df['Clean_Review'].apply(analyze_sentiment)
    df['Sentiment_Score'] = df['Sentiment'].apply(lambda x: x['compound'])
    df['Sentiment_Category'] = df['Sentiment_Score'].apply(
        lambda x: 'Positive' if x >= 0.05 else ('Negative' if x <= -0.05 else 'Neutral')
    )
    
    # Extract feature-specific sentiments
    feature_sentiments = df['Clean_Review'].apply(get_feature_sentiments)
    
    # Add feature sentiments as separate columns
    for feature in ['camera', 'battery', 'performance', 'display', 'build_quality', 'value']:
        df[f'{feature}_sentiment'] = feature_sentiments.apply(lambda x: x.get(feature, None))
    
    return df


def get_phone_sentiment_summary(phone_id, analyzed_df):
    """
    Generate a sentiment summary for a specific phone
    """
    phone_data = analyzed_df[analyzed_df['Product_ID'] == phone_id]
    
    if phone_data.empty:
        return None
    
    # Process reviews to separate by sentence and analyze sentiment for each sentence
    processed_positive_reviews = []
    processed_negative_reviews = []
    
    # Get all reviews
    all_reviews = phone_data['Reviews'].tolist()
    
    # Process each review into sentences and analyze sentiment for each sentence
    for review in all_reviews:
        if isinstance(review, str):
            # Split review into sentences
            sentences = [s.strip() for s in re.split(r'[.!?]+', review) if s.strip()]
            
            # Analyze sentiment for each sentence
            for sentence in sentences:
                if len(sentence) < 5:  # Skip very short fragments
                    continue
                    
                sentiment_score = analyze_sentiment(sentence)['compound']
                
                # Add to appropriate list based on sentiment
                if sentiment_score > 0.2:  # Clearly positive sentences
                    processed_positive_reviews.append(sentence)
                elif sentiment_score < -0.2:  # Clearly negative sentences
                    processed_negative_reviews.append(sentence)
    
    # Sort reviews by absolute sentiment score to get the most extreme ones first
    if processed_positive_reviews:
        processed_positive_reviews = sorted(
            processed_positive_reviews, 
            key=lambda x: -analyze_sentiment(x)['compound']
        )
    
    if processed_negative_reviews:
        processed_negative_reviews = sorted(
            processed_negative_reviews, 
            key=lambda x: analyze_sentiment(x)['compound']
        )
    
    # Count sentences by sentiment for pie chart
    total_sentences = len(processed_positive_reviews) + len(processed_negative_reviews)
    neutral_reviews = sum(1 for review in all_reviews if isinstance(review, str) for sentence in re.split(r'[.!?]+', review) 
                          if sentence.strip() and len(sentence.strip()) >= 5 
                          and abs(analyze_sentiment(sentence.strip())['compound']) <= 0.2)
    
    total_sentences += neutral_reviews
    
    # Calculate sentiment percentages based on sentences
    if total_sentences > 0:
        positive_percentage = len(processed_positive_reviews) / total_sentences * 100
        negative_percentage = len(processed_negative_reviews) / total_sentences * 100
        neutral_percentage = neutral_reviews / total_sentences * 100
    else:
        positive_percentage = negative_percentage = neutral_percentage = 0
    
    # Feature-specific sentiment
    features = ['camera', 'battery', 'performance', 'display', 'build_quality', 'value']
    feature_scores = {}
    
    for feature in features:
        feature_values = phone_data[f'{feature}_sentiment'].dropna()
        if len(feature_values) > 0:
            avg_score = feature_values.mean()
            feature_scores[feature] = avg_score
        else:
            feature_scores[feature] = 0
    
    return {
        'overall': {
            'positive': positive_percentage,
            'negative': negative_percentage,
            'neutral': neutral_percentage,
            'total_reviews': total_sentences  # Total sentence count
        },
        'features': feature_scores,
        'positive_reviews': processed_positive_reviews[:10],  # Return top 10 sentences
        'negative_reviews': processed_negative_reviews[:10]   # Return top 10 sentences
    }
