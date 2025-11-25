import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import pandas as pd
from recommender import HeadphoneRecommender
import traceback


class MusicHeadphoneApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Intelligent Music Headphone Recommendation System")
        self.root.geometry("900x700")

        # Set UI styles
        self.setup_styles()

        # Initialize recommender
        self.recommender = HeadphoneRecommender()
        self.load_recommender_models()

        self.setup_ui()

    def setup_styles(self):
        """Setup UI styles"""
        style = ttk.Style()
        style.theme_use('clam')  # Use modern theme

    def load_recommender_models(self):
        """Load recommender models"""
        try:
            self.recommender.load_models()
            print("Recommender initialized successfully")
        except Exception as e:
            error_msg = f"Failed to load models:\n{str(e)}\n\nPlease run TrainModel.py first to train the models."
            messagebox.showerror("Model Loading Error", error_msg)
            print(f"Error loading models: {str(e)}")
            traceback.print_exc()

    def setup_ui(self):
        """Setup user interface"""
        main_frame = ttk.Frame(self.root, padding="15")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Title
        title_label = ttk.Label(
            main_frame,
            text="Intelligent Music Headphone Recommendation System",
            font=("Microsoft YaHei UI", 18, "bold")
        )
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))

        # Subtitle
        subtitle_label = ttk.Label(
            main_frame,
            text="Recommend the best headphones based on song audio features",
            font=("Microsoft YaHei UI", 10)
        )
        subtitle_label.grid(row=1, column=0, columnspan=2, pady=(0, 15))

        # Input frame
        input_frame = ttk.LabelFrame(
            main_frame,
            text="Song Audio Feature Input",
            padding="15"
        )
        input_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))

        # Feature input fields
        self.feature_entries = {}
        features = [
            ('danceability', 'Danceability (0-1)', 0.5, 'How suitable the song is for dancing (0 = not suitable, 1 = highly suitable)'),
            ('energy', 'Energy (0-1)', 0.5, 'Intensity and activity level of the song'),
            ('loudness', 'Loudness (-60 to 0 dB)', -10, 'Overall loudness of the track'),
            ('speechiness', 'Speechiness (0-1)', 0.1, 'Detects spoken words in the track'),
            ('acousticness', 'Acousticness (0-1)', 0.1, 'Likelihood the track is acoustic'),
            ('instrumentalness', 'Instrumentalness (0-1)', 0.1, 'Probability the track contains no vocals'),
            ('liveness', 'Liveness (0-1)', 0.1, 'Detects audience presence in the recording'),
            ('valence', 'Valence (0-1)', 0.5, 'Positivity of the musical emotion'),
            ('tempo', 'Tempo (BPM)', 120, 'Estimated overall tempo of the track')
        ]

        # Two-column layout
        for i, (feature, label, default, tooltip) in enumerate(features):
            row = i % 5
            col_offset = (i // 5) * 3

            label_widget = ttk.Label(input_frame, text=label)
            label_widget.grid(row=row, column=col_offset, sticky=tk.W, padx=(0, 10), pady=5)

            entry = ttk.Entry(input_frame, width=12)
            entry.insert(0, str(default))
            entry.grid(row=row, column=col_offset + 1, padx=(0, 20), pady=5)
            self.feature_entries[feature] = entry

            self.create_tooltip(label_widget, tooltip)

        # Buttons
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=3, column=0, columnspan=2, pady=15)

        recommend_btn = ttk.Button(
            button_frame,
            text="Recommend Headphones",
            command=self.recommend_headphones,
            width=15
        )
        recommend_btn.pack(side=tk.LEFT, padx=5)

        clear_btn = ttk.Button(
            button_frame,
            text="Clear Input",
            command=self.clear_inputs,
            width=15
        )
        clear_btn.pack(side=tk.LEFT, padx=5)

        example_btn = ttk.Button(
            button_frame,
            text="Load Example",
            command=self.load_example,
            width=15
        )
        example_btn.pack(side=tk.LEFT, padx=5)

        # Result display
        self.result_frame = ttk.LabelFrame(
            main_frame,
            text="Recommendation Results",
            padding="15"
        )
        self.result_frame.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))

        self.result_text = scrolledtext.ScrolledText(
            self.result_frame,
            wrap=tk.WORD,
            width=80,
            height=15,
            font=("Microsoft YaHei UI", 10)
        )
        self.result_text.pack(fill=tk.BOTH, expand=True)

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(4, weight=1)

        self.show_welcome_message()

    def create_tooltip(self, widget, text):
        """Create tooltip"""

        def on_enter(event):
            tooltip = tk.Toplevel()
            tooltip.wm_overrideredirect(True)
            tooltip.wm_geometry(f"+{event.x_root + 10}+{event.y_root + 10}")

            label = ttk.Label(
                tooltip,
                text=text,
                background="#ffffe0",
                relief=tk.SOLID,
                borderwidth=1,
                wraplength=250
            )
            label.pack()

            widget.tooltip = tooltip

        def on_leave(event):
            if hasattr(widget, 'tooltip'):
                widget.tooltip.destroy()
                del widget.tooltip

        widget.bind('<Enter>', on_enter)
        widget.bind('<Leave>', on_leave)

    def get_input_features(self):
        """Get input feature values"""
        features = {}
        errors = []

        for feature, entry in self.feature_entries.items():
            try:
                value = float(entry.get())

                if feature in ['danceability', 'energy', 'speechiness',
                               'acousticness', 'instrumentalness', 'liveness', 'valence']:
                    if value < 0 or value > 1:
                        errors.append(f"{feature} must be between 0 and 1")
                    value = max(0, min(1, value))

                elif feature == 'loudness':
                    if value < -60 or value > 0:
                        errors.append(f"{feature} must be between -60 and 0 dB")

                elif feature == 'tempo':
                    if value < 0 or value > 250:
                        errors.append(f"{feature} must be within a reasonable BPM range (0-250)")

                features[feature] = value

            except ValueError:
                errors.append(f"{feature}: Please enter a valid number")

        if errors:
            messagebox.showerror("Input Error", "\n".join(errors))
            return None

        return features

    def recommend_headphones(self):
        """Run recommendation"""
        features = self.get_input_features()
        if features is None:
            return

        try:
            self.show_loading()
            self.root.update()

            result = self.recommender.recommend_headphones(features)

            self.show_results(result, features)

        except Exception as e:
            error_msg = f"Error during recommendation:\n{str(e)}"
            messagebox.showerror("Error", error_msg)
            print(f"Error: {str(e)}")
            traceback.print_exc()

    def show_loading(self):
        """Show loading state"""
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, "Analyzing song features and recommending headphones...\n\n")
        self.result_text.insert(tk.END, "Please wait...")

    def show_welcome_message(self):
        """Show welcome message"""
        welcome_text = """
Welcome to the Intelligent Music Headphone Recommendation System!

Instructions:
1. Enter the audio feature parameters of your song above
2. Click "Recommend Headphones" to get results
3. Use "Load Example" to quickly fill sample data
4. The system will predict the song genre and recommend the best matching headphones

Tips:
- All features have default values. Adjust them based on your song
- Hover over labels to see detailed descriptions
"""
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, welcome_text)

    def show_results(self, result, features):
        """Display recommendation results"""
    def show_results(self, result, features):
        """Display recommendation results"""
        self.result_text.delete(1.0, tk.END)

        # Title
        self.result_text.insert(tk.END, "=" * 70 + "\n")
        self.result_text.insert(tk.END, "Recommendation Results\n")
        self.result_text.insert(tk.END, "=" * 70 + "\n\n")

        # Input summary
        self.result_text.insert(tk.END, "Input Feature Summary:\n")
        self.result_text.insert(tk.END, f"  Danceability: {features['danceability']:.2f} | ")
        self.result_text.insert(tk.END, f"Energy: {features['energy']:.2f} | ")
        self.result_text.insert(tk.END, f"Tempo: {features['tempo']:.0f} BPM\n")
        self.result_text.insert(tk.END, f"  Acousticness: {features['acousticness']:.2f} | ")
        self.result_text.insert(tk.END, f"Valence: {features['valence']:.2f}\n\n")

        # Predicted genre
        self.result_text.insert(tk.END, "Predicted Genre:\n")
        self.result_text.insert(tk.END, f"  {result['predicted_genre'].upper()}\n", "genre")
        self.result_text.insert(tk.END, f"  (Confidence: {result['genre_confidence']:.1%})\n\n")

        # Styles
        self.result_text.tag_config("genre", foreground="blue",
                                    font=("Microsoft YaHei UI", 12, "bold"))
        self.result_text.tag_config("headphone", foreground="darkgreen",
                                    font=("Microsoft YaHei UI", 11, "bold"))

        # Headphone recommendations
        self.result_text.insert(tk.END, "=" * 70 + "\n")
        self.result_text.insert(tk.END, "Recommended Headphones:\n")
        self.result_text.insert(tk.END, "=" * 70 + "\n\n")

        if not result['recommendations']:
            self.result_text.insert(tk.END, "Sorry, no matching headphone recommendations were found.\n")
        else:
            for i, rec in enumerate(result['recommendations'], 1):
                self.result_text.insert(tk.END, f"[Recommendation {i}]\n", "headphone")
                self.result_text.insert(tk.END, f"  Brand: {rec['brand']}\n")
                self.result_text.insert(tk.END, f"  Model: {rec['model']}\n")
                self.result_text.insert(tk.END, f"  Type: {rec['type']}\n")
                self.result_text.insert(tk.END, f"  Match Score: {rec['match_score']:.3f}\n")

                if 'suitable_genres' in rec:
                    genres_str = ", ".join(rec['suitable_genres'])
                    self.result_text.insert(tk.END, f"  Suitable Genres: {genres_str}\n")

                self.result_text.insert(tk.END, "\n")

        self.result_text.insert(tk.END, "=" * 70 + "\n")
        self.result_text.see(1.0)

    def clear_inputs(self):
        """Clear input fields"""
        for entry in self.feature_entries.values():
            entry.delete(0, tk.END)

        self.result_text.delete(1.0, tk.END)
        self.show_welcome_message()

    def load_example(self):
        """Load example feature sets"""
        examples = [
            {
                'name': 'EDM',
                'features': {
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
            },
            {
                'name': 'Classical',
                'features': {
                    'danceability': 0.25,
                    'energy': 0.35,
                    'loudness': -18.0,
                    'speechiness': 0.04,
                    'acousticness': 0.95,
                    'instrumentalness': 0.90,
                    'liveness': 0.15,
                    'valence': 0.45,
                    'tempo': 90
                }
            },
            {
                'name': 'Pop',
                'features': {
                    'danceability': 0.70,
                    'energy': 0.75,
                    'loudness': -6.5,
                    'speechiness': 0.12,
                    'acousticness': 0.15,
                    'instrumentalness': 0.0,
                    'liveness': 0.10,
                    'valence': 0.80,
                    'tempo': 115
                }
            }
        ]

        choice_window = tk.Toplevel(self.root)
        choice_window.title("Select Example Data")
        choice_window.geometry("300x200")
        choice_window.transient(self.root)
        choice_window.grab_set()

        ttk.Label(choice_window, text="Choose an example to load:",
                  font=("Microsoft YaHei UI", 11)).pack(pady=15)

        for example in examples:
            btn = ttk.Button(
                choice_window,
                text=example['name'],
                command=lambda e=example: self.apply_example(e['features'], choice_window),
                width=20
            )
            btn.pack(pady=5)

    def apply_example(self, example_features, window):
        """Apply example feature values"""
        self.clear_inputs()
        for feature, value in example_features.items():
            self.feature_entries[feature].insert(0, str(value))
        window.destroy()


def main():
    root = tk.Tk()
    app = MusicHeadphoneApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
