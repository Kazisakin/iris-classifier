# Iris Flower Classification using Machine Learning

## Problem Statement

The classification of flower species based on physical measurements is a fundamental problem in pattern recognition and machine learning. Given a set of features such as petal and sepal dimensions, the objective is to accurately predict the species of an Iris flower.

This project addresses the challenge of building a reliable classification model that can distinguish between three Iris species: Setosa, Versicolor, and Virginica. The goal is to develop a complete machine learning pipeline that includes data preprocessing, model training, evaluation, testing, and deployment.

## Gaol

As a computer science student exploring the field of machine learning, I wanted to work on a project that covers the entire ML workflow rather than just model training. Many tutorials focus solely on building models, but in real-world scenarios, we also need to consider testing, deployment, and user interaction.

This project gave me the opportunity to:

- Understand the complete lifecycle of an ML application
- Practice writing clean, modular code
- Learn how to evaluate models using cross-validation
- Implement unit testing for machine learning systems
- Deploy a model as an interactive web application

## Dataset

The Iris dataset is a classic benchmark dataset in machine learning, introduced by statistician Ronald Fisher in 1936. It is readily available through scikit-learn and requires no external download.

| Property | Value |
|----------|-------|
| Total Samples | 150 |
| Features | 4 (sepal length, sepal width, petal length, petal width) |
| Classes | 3 (Setosa, Versicolor, Virginica) |
| Samples per Class | 50 |

## Methodology

The project follows a structured approach to building and deploying the classifier:

1. **Data Loading**: The dataset is loaded using scikit-learn's built-in function, ensuring reproducibility and ease of use.

2. **Data Splitting**: The data is split into training (80%) and testing (20%) sets using stratified sampling to maintain class distribution.

3. **Model Selection**: A Random Forest Classifier is used due to its robustness and ability to handle multi-class classification without extensive hyperparameter tuning.

4. **Evaluation**: The model is evaluated using accuracy, precision, recall, and F1-score. Additionally, 5-fold cross-validation is performed to ensure the results are not biased by a particular train-test split.

5. **Testing**: Unit tests are written using pytest to validate data loading, model training, and prediction functionality.

6. **Deployment**: The trained model is deployed as a web application using Streamlit, allowing users to input flower measurements and receive predictions in real time.

## Results

The trained model achieved the following performance metrics:

| Metric | Score |
|--------|-------|
| Test Accuracy | 96.67% |
| Cross-Validation Accuracy | 96.67% (± 4.22%) |

Classification Report:

| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| Setosa | 1.00 | 1.00 | 1.00 |
| Versicolor | 1.00 | 0.90 | 0.95 |
| Virginica | 0.91 | 1.00 | 0.95 |

The model performs well across all three classes, with Setosa being the easiest to classify due to its distinct petal measurements.

## Project Structure
```
iris-classifier/
├── train_model.py      # Model training pipeline
├── app.py              # Streamlit web application
├── test_model.py       # Unit tests
├── model.pkl           # Trained model (generated after training)
├── requirements.txt    # Dependencies
├── .gitignore          # Git ignore file
└── README.md           # Project documentation
```

## Installation and Setup

### Prerequisites

- Python 3.9 or higher
- pip package manager

### Steps

1. Clone the repository:
```bash
git clone https://github.com/yourusername/iris-classifier.git
cd iris-classifier
```

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

3. Train the model:
```bash
python train_model.py
```

4. Run the unit tests:
```bash
pytest test_model.py -v
```

5. Launch the web application:
```bash
streamlit run app.py
```

The application will be accessible at `http://localhost:8501`.

## Usage

Once the web application is running, you can:

1. Adjust the sliders to input the flower measurements (sepal length, sepal width, petal length, petal width)
2. Click the "Predict" button
3. View the predicted species along with confidence scores for each class

## Technologies Used

- **Python** - Programming language
- **scikit-learn** - Machine learning library
- **Streamlit** - Web application framework
- **pytest** - Testing framework
- **NumPy** - Numerical computing

## Limitations and Future Work

While the current implementation achieves good accuracy, there are areas for improvement:

- The dataset is relatively small and well-balanced, which may not reflect real-world scenarios
- Only one algorithm (Random Forest) was tested; comparing multiple algorithms could provide better insights
- The web interface is basic and could be enhanced with visualizations such as decision boundaries

In the future, I plan to extend this project by experimenting with other classifiers, adding data visualization, and deploying the application to a cloud platform.

## References

- Fisher, R.A. (1936). The use of multiple measurements in taxonomic problems. Annals of Eugenics, 7(2), 179-188.
- scikit-learn documentation: https://scikit-learn.org/stable/datasets/toy_dataset.html#iris-dataset
- Streamlit documentation: https://docs.streamlit.io/

## Author

**Your Name**  
Computer Science Student  
GitHub: [@yourusername](https://github.com/yourusername)

## License

This project is submitted as part of academic coursework. Feel free to use it for learning purposes.