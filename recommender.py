import pandas as pd
import pickle
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import os


class HeadphoneRecommender:
    def __init__(self):
        self.genre_classifier = None
        self.scaler = None
        self.label_encoder = None
        self.headphone_database = None
        self.headphone_genre_weights = None

    def load_headphone_database(self, csv_path='data/headphone_database.csv'):
        """Load headphone database from CSV file"""
        try:
            encodings = ['utf-8', 'latin1', 'iso-8859-1', 'cp1252']

            for encoding in encodings:
                try:
                    df = pd.read_csv(csv_path, encoding=encoding)
                    print(f"✓ Headphone database loaded with encoding: {encoding}")
                    break
                except UnicodeDecodeError:
                    continue

            print(f"Loaded headphone database with {len(df)} models")
            print(f"Columns: {df.columns.tolist()}")

            required_cols = ['brand', 'model', 'series', 'type', 'suitable_genres']
            missing_cols = [col for col in required_cols if col not in df.columns]

            if missing_cols:
                print(f"Warning: Missing columns: {missing_cols}")
                print("Using fallback database...")
                return self.load_fallback_database()

            if 'suitable_genres' in df.columns:
                if df['suitable_genres'].dtype == 'object':
                    df['suitable_genres'] = df['suitable_genres'].apply(
                        lambda x: [g.strip() for g in str(x).split(',') if g.strip()] if pd.notna(x) else []
                    )
            return df

        except FileNotFoundError:
            print(f"Headphone database CSV not found at {csv_path}")
            print("Using fallback database...")
            return self.load_fallback_database()
        except Exception as e:
            print(f"Error loading headphone database: {str(e)}")
            print("Using fallback database...")
            return self.load_fallback_database()

    def load_fallback_database(self):
        """Fallback database (used if CSV is missing or invalid)"""
        headphones = [
            {'brand': 'Sennheiser', 'model': 'HD 800 S', 'series': 'HD 800 Series', 'type': 'Open-back Over-ear',
             'suitable_genres': ['classical', 'jazz', 'acoustic']},
            {'brand': 'Sony', 'model': 'WH-1000XM5', 'series': 'WH-1000XM series',
             'type': 'Wireless Noise-cancelling Over-ear', 'suitable_genres': ['electronic', 'pop', 'hiphop']},
            {'brand': 'Beats', 'model': 'Studio Pro', 'series': 'Beats Studio Series',
             'type': 'Wireless Noise-cancelling Over-ear', 'suitable_genres': ['hiphop', 'pop', 'electronic']},
            {'brand': 'Audio-Technica', 'model': 'ATH-M50x', 'series': 'ATH-M series',
             'type': 'Closed-back Monitor', 'suitable_genres': ['rock', 'pop', 'electronic']},
            {'brand': 'Beyerdynamic', 'model': 'DT 1990 Pro', 'series': 'DT series',
             'type': 'Open-back Professional', 'suitable_genres': ['classical', 'jazz', 'acoustic']},
            {'brand': 'AKG', 'model': 'K812 Pro', 'series': 'AKG K Series', 'type': 'Open-back Reference',
             'suitable_genres': ['classical', 'orchestral', 'monitoring']},
            {'brand': 'JBL', 'model': 'TUNE 770NC', 'series': 'JBL TUNE Series',
             'type': 'Wireless Noise-cancelling', 'suitable_genres': ['electronic', 'pop', 'hiphop']},
            {'brand': 'Bose', 'model': 'QuietComfort Ultra', 'series': 'Bose QuietComfort Series',
             'type': 'Wireless Noise-cancelling Over-ear', 'suitable_genres': ['pop', 'acoustic', 'classical']}
        ]
        print(f"Using fallback database with {len(headphones)} headphone models")
        return pd.DataFrame(headphones)

    def generate_genre_weights(self):
        """Generate genre weights from headphone database"""
        if self.headphone_database is None:
            raise ValueError("Headphone database not loaded")

        genre_weights = {}

        for _, headphone in self.headphone_database.iterrows():
            series = headphone['series']
            genres = headphone['suitable_genres']

            if not isinstance(genres, list):
                print(f"Warning: genres for {series} is not a list: {genres}")
                continue

            weights = {}
            for i, genre in enumerate(genres):
                weight = 1.0 - (i * 0.2)
                weights[genre] = max(0.4, weight)

            genre_weights[series] = weights

        print(f"Generated genre weights for {len(genre_weights)} headphone series")
        return genre_weights

    def load_models(self, model_dir='model'):
        """Load trained models"""
        try:
            required_files = ['genre_classifier.pkl', 'scaler.pkl', 'label_encoder.pkl']
            missing_files = []

            for file in required_files:
                if not os.path.exists(os.path.join(model_dir, file)):
                    missing_files.append(file)

            if missing_files:
                raise FileNotFoundError(
                    f"Missing model files: {missing_files}\n"
                    f"Please run TrainModel.py first to train and save the models."
                )

            with open(f'{model_dir}/genre_classifier.pkl', 'rb') as f:
                self.genre_classifier = pickle.load(f)

            with open(f'{model_dir}/scaler.pkl', 'rb') as f:
                self.scaler = pickle.load(f)

            with open(f'{model_dir}/label_encoder.pkl', 'rb') as f:
                self.label_encoder = pickle.load(f)

            print("✓ Models loaded successfully")
            print(f"  - Trained genres: {list(self.label_encoder.classes_)}")

            self.headphone_database = self.load_headphone_database()
            self.headphone_genre_weights = self.generate_genre_weights()

        except Exception as e:
            raise Exception(f"Error loading models: {str(e)}")

    def preprocess_song_features(self, song_features):
        """Preprocess input song features"""
        required_features = ['danceability', 'energy', 'speechiness',
                             'acousticness', 'instrumentalness', 'liveness',
                             'valence']

        missing = [f for f in required_features if f not in song_features]
        if missing:
            raise ValueError(f"Missing required features: {missing}")

        feature_dict = {
            'danceability': song_features['danceability'],
            'energy': song_features['energy'],
            'loudness_norm': (song_features.get('loudness', -10) + 60) / 60,
            'speechiness': song_features['speechiness'],
            'acousticness': song_features['acousticness'],
            'instrumentalness': song_features['instrumentalness'],
            'liveness': song_features['liveness'],
            'valence': song_features['valence'],
            'tempo_norm': (song_features.get('tempo', 120) - 50) / 150
        }

        features_df = pd.DataFrame([feature_dict])
        return self.scaler.transform(features_df)

    def predict_genre(self, song_features):
        """Predict music genre from song features"""
        if self.genre_classifier is None:
            raise ValueError("Model not loaded. Call load_models() first.")

        processed_features = self.preprocess_song_features(song_features)
        genre_encoded = self.genre_classifier.predict(processed_features)[0]
        genre = self.label_encoder.inverse_transform([genre_encoded])[0]
        probabilities = self.genre_classifier.predict_proba(processed_features)[0]

        return genre, probabilities

    def recommend_headphones(self, song_features, top_n=3, price_filter=None):
        """Recommend headphones based on predicted genre and matching weights"""
        try:
            genre, genre_probs = self.predict_genre(song_features)

            print(f"Predicted genre: {genre}")
            print(f"Genre probabilities: {dict(zip(self.label_encoder.classes_, genre_probs))}")

            scores = []
            for _, headphone in self.headphone_database.iterrows():
                series = headphone['series']

                if price_filter and 'price_tier' in headphone:
                    if headphone['price_tier'] not in price_filter:
                        continue

                genre_weights = self.headphone_genre_weights.get(series, {})

                score = genre_weights.get(genre, 0) * 0.7

                for other_genre, weight in genre_weights.items():
                    if other_genre != genre:
                        try:
                            genre_idx = list(self.label_encoder.classes_).index(other_genre)
                            score += weight * genre_probs[genre_idx] * 0.3
                        except ValueError:
                            continue

                scores.append((series, score, headphone))

            if not scores:
                print("Warning: No headphones matched the criteria")
                return {
                    'predicted_genre': genre,
                    'genre_confidence': round(float(max(genre_probs)), 3),
                    'recommendations': []
                }

            recommendations = sorted(scores, key=lambda x: x[1], reverse=True)[:top_n]

            detailed_recommendations = []
            for series, score, headphone in recommendations:
                headphone_info = {
                    'brand': headphone['brand'],
                    'model': headphone['model'],
                    'series': headphone['series'],
                    'type': headphone['type'],
                    'suitable_genres': headphone['suitable_genres'],
                    'match_score': round(float(score), 3)
                }

                if 'price_tier' in headphone:
                    headphone_info['price_tier'] = headphone['price_tier']

                detailed_recommendations.append(headphone_info)

            return {
                'predicted_genre': genre,
                'genre_confidence': round(float(max(genre_probs)), 3),
                'recommendations': detailed_recommendations
            }

        except Exception as e:
            print(f"Error in recommend_headphones: {str(e)}")
            raise


if __name__ == "__main__":
    print("Testing HeadphoneRecommender...")

    recommender = HeadphoneRecommender()

    try:
        recommender.load_models()

        test_features = {
            'danceability': 0.85,
            'energy': 0.92,
            'loudness': -4.2,
            'speechiness': 0.08,
            'acousticness': 0.03,
            'instrumentalness': 0.15,
            'liveness': 0.12,
            'valence': 0.65,
            'tempo': 128
        }

        print("Test song features:", test_features)
        result = recommender.recommend_headphones(test_features)

        print("" + "=" * 50)
        print("RECOMMENDATION RESULTS")
        print("=" * 50)
        print(f"Predicted Genre: {result['predicted_genre']}")
        print(f"Confidence: {result['genre_confidence']}")
        print("Recommended Headphones:")
        for i, rec in enumerate(result['recommendations'], 1):
            print(f"{i}. {rec['brand']} {rec['model']}")
            print(f"   Type: {rec['type']}")
            print(f"   Match Score: {rec['match_score']}")
            print(f"   Suitable Genres: {', '.join(rec['suitable_genres'])}")

    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
