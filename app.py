import streamlit as st
import pickle
import numpy as np

st.set_page_config(page_title="Iris Classifier", page_icon="#")


@st.cache_resource
def load_model():
    with open('model.pkl', 'rb') as f:
        return pickle.load(f)


def main():
    st.title("Iris Flower Classifier")
    
    model = load_model()
    
    col1, col2 = st.columns(2)
    
    with col1:
        sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.8, 0.1)
        sepal_width = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.0, 0.1)
    
    with col2:
        petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 4.0, 0.1)
        petal_width = st.slider("Petal Width (cm)", 0.1, 2.5, 1.2, 0.1)
    
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    
    if st.button("Predict", type="primary"):
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        
        species = ['Setosa', 'Versicolor', 'Virginica']
        
        st.subheader(f"Prediction: {species[prediction]}")
        
        for i, name in enumerate(species):
            st.progress(probabilities[i], text=f"{name}: {probabilities[i]:.1%}")


if __name__ == "__main__":
    main()