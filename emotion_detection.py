import streamlit as st
import joblib
import numpy as np
import matplotlib.pyplot as plt

# Load trained model and vectorizer
model = joblib.load("best_model.pkl")        
vectorizer = joblib.load("tfidf_vectorizer.pkl")  

# Emoji dictionary
emotion_emoji_dict = {
    "happy": "😊",
    "sad": "😢",
    "angry": "😡",
    "surprised": "😲",
    "neutral": "😐",
    "love": "❤️",
    "excited": "🤩"
}

# Prediction function
def predict_emotion(text):
    text_vectorized = vectorizer.transform([text])
    prediction = model.predict(text_vectorized)[0]
    proba = model.predict_proba(text_vectorized)[0]
    return prediction, proba, model.classes_

# Streamlit app
def main():
    st.title("Emotion Detection App 😊")
    st.subheader("Identify emotions in your text using NLP and Machine Learning")

    user_input = st.text_area("Enter your text here:")

    if st.button("Predict Emotion"):
        if user_input.strip() != "":
            prediction, proba, classes = predict_emotion(user_input)
            emoji = emotion_emoji_dict.get(prediction, "❓")

            # Show prediction
            st.success(f"**Predicted Emotion:** {prediction} {emoji}")
            st.write(f"Confidence: {np.max(proba)*100:.2f}%")

            # Random color palette for bar graph
            colors = np.random.rand(len(classes), 3)  # RGB random colors

            # Bar graph for probabilities
            fig, ax = plt.subplots()
            ax.bar(classes, proba, color=colors)
            ax.set_ylabel("Probability")
            ax.set_xlabel("Emotions")
            ax.set_title("Emotion Prediction Probabilities")
            plt.xticks(rotation=45)
            st.pyplot(fig)
        else:
            st.warning("Please enter some text first.")

    # Footer
    st.markdown("---")
    st.markdown("<h5 style='text-align: center; color: grey;'>🚀 Deployed by Hafiza Mehak Arif</h5>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()
