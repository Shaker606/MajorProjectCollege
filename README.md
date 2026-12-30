# 🛡️ Enhancing Phishing Detection Using a Hybrid Deep Learning Approach

## 📌 Project Overview

Phishing attacks are one of the major cybersecurity threats affecting individuals and organizations. Attackers create deceptive URLs to trick users into visiting fraudulent websites and revealing sensitive information.

**Enhancing Phishing Detection** is a web-based phishing URL detection system that uses deep learning techniques to identify potentially malicious URLs.

The project integrates **Bidirectional Long Short-Term Memory (Bi-LSTM)** and **Bidirectional Gated Recurrent Unit (Bi-GRU)** models to analyze URL patterns and classify URLs.

The system is developed using Python and Django, providing a user-friendly web interface for dataset uploading, preprocessing, model training, and performance evaluation.

## 🎯 Project Objectives

- Detect phishing and legitimate URLs using deep learning.
- Implement Bi-LSTM and Bi-GRU classification models.
- Provide a simple and interactive web application.
- Support dataset uploading and preprocessing.
- Evaluate model performance using classification metrics.
- Improve the identification of suspicious URLs.

## ✨ Key Features

- 📂 **Dataset Upload:** Upload phishing URL datasets.
- 🔄 **Data Preprocessing:** Prepare and organize URL data.
- 📊 **Data Splitting:** Split the dataset into training and testing sets.
- 🧠 **Bi-LSTM Training:** Train a bidirectional LSTM model.
- ⚡ **Bi-GRU Training:** Train a bidirectional GRU model.
- 📈 **Performance Evaluation:** Evaluate model performance.
- 🌐 **Django Web Interface:** Interact with the system through a web dashboard.

## 🧠 Deep Learning Models

### 1. Bi-LSTM (Bidirectional Long Short-Term Memory)

Bi-LSTM processes URL sequences in both forward and backward directions. This helps the model learn contextual patterns from URL characters.

### 2. Bi-GRU (Bidirectional Gated Recurrent Unit)

Bi-GRU uses gated recurrent units to learn sequential patterns in URLs from both directions.

Both models are used to classify URLs into the categories supported by the training dataset.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Django | Web application framework |
| TensorFlow / Keras | Deep learning implementation |
| Bi-LSTM | URL classification model |
| Bi-GRU | URL classification model |
| Pandas | Dataset processing |
| NumPy | Numerical operations |
| Scikit-learn | Data splitting and evaluation |
| HTML, CSS | Frontend development |
| SQLite | Database |

## 📁 Project Structure

MajorProjectCollege/
│
├── radio_applications/
│   ├── application/
│   │   ├── views.py
│   │   ├── models.py
│   │   └── ...
│   │
│   ├── model/
│   ├── static/
│   ├── template/
│   ├── uploaded/
│   ├── Phising_detection/
│   ├── manage.py
│   └── db.sqlite3
│
├── Untitled.ipynb
├── README.md
└── .gitignore


*Note: This is an overview of the project structure. Some generated files and datasets may not be included in the GitHub repository.*

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10
- pip
- Git

### Step 1: Clone the Repository

bash

git clone https://github.com/Shaker606/MajorProjectCollege.git


### Step 2: Navigate to the Project Directory

bash
cd MajorProjectCollege/radio_applications


### Step 3: Install Dependencies

bash

pip install django tensorflow pandas numpy scikit-learn joblib

If the project has a `requirements.txt` file, use:

bash

pip install -r requirements.txt


### Step 4: Run Database Migrations


python manage.py migrate

### Step 5: Start the Django Server

python manage.py runserver

### Step 6: Open the Application

Open your browser and visit:

http://127.0.0.1:8000/

## 🔄 System Workflow

1. Start the Django web application.
2. Upload the phishing URL dataset.
3. Perform data preprocessing and splitting.
4. Train the Bi-LSTM model.
5. Train the Bi-GRU model.
6. Evaluate the model performance.
7. Compare the evaluation results.

## 📊 Performance Evaluation

The models can be evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

Actual evaluation results should be added here after running both models.

## 🔮 Future Enhancements

- Develop real-time URL classification.
- Improve detection of previously unseen phishing URLs.
- Add additional machine learning and deep learning models.
- Enhance the user interface and visualization.
- Deploy the application to a cloud platform.

## 👨‍💻 Author

**Mohammed Shaker**

GitHub: [@Shaker606](https://github.com/Shaker606)
