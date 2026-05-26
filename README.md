# 📰 Fake News Detection System using Machine Learning

## 📌 Project Overview
This project is a **Flask-based web application** that detects whether a given news article is **FAKE or REAL** using Machine Learning.  
It uses **TF-IDF vectorization** and a **Logistic Regression model** trained on labeled news datasets.

---

## 🚀 Features
- 🧠 Machine Learning-based classification
- 🌐 Simple web interface using Flask
- 📝 User can input any news text
- ⚡ Instant prediction (FAKE / REAL)
- 📊 Trained using real-world dataset

---

## 🛠️ Technologies Used
- Python
- Flask
- Pandas
- Scikit-learn
- HTML & CSS

---

## 📁 Project Structure
Fake-News-Detection/
│
├── app.py
├── model.py
├── requirements.txt
│
├── templates/
│ └── index.html
│
└── static/
└── style.css


---

## 🧠 How It Works
1. Dataset is loaded and cleaned
2. Text is converted into numerical form using **TF-IDF Vectorizer**
3. Model is trained using **Logistic Regression**
4. User inputs news in web UI
5. Model predicts:
   - REAL 🟢
   - FAKE 🔴

---

## 📊 Dataset Information

This project uses the **Fake and Real News Dataset**.

### 📌 Dataset Source:
- Kaggle Dataset:
  https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

---

### 📂 Dataset Description:

The dataset contains two CSV files:

### 1. Fake.csv
- Contains fake news articles
- Label assigned: **FAKE**
- Columns include:
  - title
  - text
  - subject
  - date

### 2. True.csv
- Contains real news articles
- Label assigned: **REAL**
- Columns include:
  - title
  - text
  - subject
  - date

---

### 🔗 Final Dataset Used in Model:
Both datasets are merged:

| Text | Label |
|------|------|
| News article content | FAKE / REAL |

---

## ⚙️ Installation & Run

### 1. Clone repository
```bash
git clone https://github.com/your-username/Fake-News-Detection.git
cd Fake-News-Detection
