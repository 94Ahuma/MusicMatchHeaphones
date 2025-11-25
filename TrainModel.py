import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import os


class MusicHeadphoneTrainer:
    def __init__(self):
        self.genre_classifier = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_columns = [
            'danceability', 'energy', 'loudness_norm',
            'speechiness', 'acousticness', 'instrumentalness',
            'liveness', 'valence', 'tempo_norm'
        ]

    def load_spotify_data(self, csv_path='data/spotify_songs.csv'):
        """Load Spotify song dataset"""
        print(f"Loading Spotify data from {csv_path}...")

        # Try multiple encodings to avoid decoding errors
        encodings = ['utf-8', 'latin1', 'iso-8859-1', 'cp1252']

        for encoding in encodings:
            try:
                df = pd.read_csv(csv_path, encoding=encoding)
                print(f"✓ Successfully loaded with encoding: {encoding}")
                print(f"Data shape: {df.shape}")
                print(f"Columns: {df.columns.tolist()}")
                print("\nFirst few rows:")
                print(df.head())
                return df
            except UnicodeDecodeError:
                print(f"Failed with encoding: {encoding}")
                continue
            except Exception as e:
                print(f"Error with encoding {encoding}: {str(e)}")
                continue

        raise ValueError("Could not read CSV file using any standard encoding.")

    def map_playlist_to_genre(self, df):
        """Map playlist names to music genres"""

        # Check required column
        if 'playlist_name' not in df.columns:
            print("Warning: 'playlist_name' column not found!")
            print(f"Available columns: {df.columns.tolist()}")

            # Search for similar column names
            possible_cols = [col for col in df.columns if 'playlist' in col.lower() or 'genre' in col.lower()]
            if possible_cols:
                print(f"Possible genre/playlist columns detected: {possible_cols}")
                print("Please update the column name in the code.")

            print("Attempting to infer genres from audio features...")
            df['genre'] = self.infer_genre_from_features(df)
            return df

        # Mapping rules
        genre_mapping = {
            # Electronic / Dance
            'Dance Pop': 'electronic', 'Dance Room': 'electronic',
            'Cardio': 'electronic', 'Pop Remix': 'electronic',
            'Dance Pop Hits': 'electronic', 'Pop Warmup 130 BPM': 'electronic',
            'EDM': 'electronic', 'House': 'electronic', 'Techno': 'electronic',

            # Pop
            'Pop': 'pop', 'Pop / Dance': 'pop',
            'Dance Pop Tunes': 'pop', 'Top Pop': 'pop',

            # Rock
            'Rock': 'rock', 'Alternative': 'rock', 'Indie': 'rock',
            'K-Party Dance Mix': 'rock', 'Dance Pop: Japan': 'rock',

            # Classical / Acoustic
            'Classical': 'classical', 'Acoustic': 'acoustic',
            '90s Dance Hits': 'pop',

            # Hip-hop
            'Hip Hop': 'hiphop', 'Rap': 'hiphop', 'R&B': 'hiphop',

            # Jazz
            'Jazz': 'jazz', 'Blues': 'jazz'
        }

        # Apply mapping
        df['genre'] = df['playlist_name'].map(genre_mapping)

        # Handle unmapped playlists
        unmapped_mask = df['genre'].isna()
        if unmapped_mask.sum() > 0:
            print(f"{unmapped_mask.sum()} songs are unmapped. Inferring genres from features...")
            df.loc[unmapped_mask, 'genre'] = self.infer_genre_from_features(df[unmapped_mask])

        return df

    def infer_genre_from_features(self, df):
        """Infer genres based on audio features"""
        genres = []

        required_cols = ['danceability', 'energy', 'acousticness',
                         'instrumentalness', 'speechiness', 'valence']

        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"Warning: Missing columns for inference: {missing_cols}")
            return ['pop'] * len(df)  # Default to pop

        for _, row in df.iterrows():
            if row['danceability'] > 0.7 and row['energy'] > 0.7:
                genres.append('electronic')
            elif row['acousticness'] > 0.6 or row['instrumentalness'] > 0.5:
                genres.append('acoustic')
            elif row['speechiness'] > 0.3:
                genres.append('hiphop')
            elif row['energy'] > 0.6 and row['valence'] > 0.6:
                genres.append('pop')
            elif row['energy'] > 0.6 and row['valence'] < 0.4:
                genres.append('rock')
            else:
                genres.append('pop')

        return genres

    def preprocess_features(self, df):
        """Preprocess audio features"""
        df = df.copy()

        required_cols = ['danceability', 'energy', 'loudness', 'speechiness',
                         'acousticness', 'instrumentalness', 'liveness',
                         'valence', 'tempo']

        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        # Normalize loudness (-60 to 0 dB → 0 to 1)
        df['loudness_norm'] = (df['loudness'] + 60) / 60
        df['loudness_norm'] = df['loudness_norm'].clip(0, 1)

        # Normalize tempo (50–200 BPM → 0 to 1)
        df['tempo_norm'] = (df['tempo'] - 50) / 150
        df['tempo_norm'] = df['tempo_norm'].clip(0, 1)

        # Fill missing values
        for col in self.feature_columns:
            if col in df.columns and df[col].isna().any():
                print(f"Filling {df[col].isna().sum()} missing values in {col}")
                df[col] = df[col].fillna(df[col].median())

        return df

    def prepare_training_data(self, csv_path='data/spotify_songs.csv'):
        """Prepare dataset for training"""
        df = self.load_spotify_data(csv_path)
        df = self.map_playlist_to_genre(df)
        df_processed = self.preprocess_features(df)
        df_processed = df_processed.dropna(subset=['genre'])

        print("\n" + "=" * 50)
        print("Genre distribution:")
        print(df_processed['genre'].value_counts())
        print("=" * 50 + "\n")

        return df_processed

    def train_genre_classifier(self, df):
        """Train genre classification model"""
        X = df[self.feature_columns]
        y = df['genre']

        print(f"Training data shape: {X.shape}")
        print(f"Number of classes: {y.nunique()}")

        y_encoded = self.label_encoder.fit_transform(y)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        print("Training Random Forest classifier...")
        self.genre_classifier = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            random_state=42,
            class_weight='balanced'
        )

        self.genre_classifier.fit(X_train_scaled, y_train)

        # Evaluation
        y_pred = self.genre_classifier.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)

        print("\n" + "=" * 50)
        print(f"Genre Classification Accuracy: {accuracy:.4f}")
        print("=" * 50)
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred,
                                    target_names=self.label_encoder.classes_))

        return accuracy

    def save_models(self, model_dir='model'):
        """Save trained models"""
        os.makedirs(model_dir, exist_ok=True)

        with open(f'{model_dir}/genre_classifier.pkl', 'wb') as f:
            pickle.dump(self.genre_classifier, f)

        with open(f'{model_dir}/scaler.pkl', 'wb') as f:
            pickle.dump(self.scaler, f)

        with open(f'{model_dir}/label_encoder.pkl', 'wb') as f:
            pickle.dump(self.label_encoder, f)

        print(f"\nModels saved successfully to '{model_dir}/'!")

    def load_models(self, model_dir='model'):
        """Load trained models"""
        with open(f'{model_dir}/genre_classifier.pkl', 'rb') as f:
            self.genre_classifier = pickle.load(f)

        with open(f'{model_dir}/scaler.pkl', 'rb') as f:
            self.scaler = pickle.load(f)

        with open(f'{model_dir}/label_encoder.pkl', 'rb') as f:
            self.label_encoder = pickle.load(f)

        print("Models loaded successfully!")


# Train and save models
if __name__ == "__main__":
    trainer = MusicHeadphoneTrainer()

    try:
        print("=" * 70)
        print("MUSIC HEADPHONE RECOMMENDER - MODEL TRAINING")
        print("=" * 70 + "\n")

        print("Step 1: Preparing training data...")
        training_data = trainer.prepare_training_data()

        print("\nStep 2: Training genre classifier...")
        accuracy = trainer.train_genre_classifier(training_data)

        print("\nStep 3: Saving models...")
        trainer.save_models()

        print("\n" + "=" * 70)
        print(f"Training completed successfully! Accuracy: {accuracy:.4f}")
        print("=" * 70)

    except Exception as e:
        print("\n" + "=" * 70)
        print(f"Error during training: {str(e)}")
        print("=" * 70)
        import traceback
        traceback.print_exc()
