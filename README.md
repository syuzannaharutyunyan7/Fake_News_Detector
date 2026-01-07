---

````markdown
# Fake_News_Detector

This project is a **Fake News Detector** built with **Python**.  
It can tell if a news article is **real** or **fake** based on its text.

---

## Dataset

We use a dataset from Kaggle:  
[Fake News Detection Dataset](https://www.kaggle.com/datasets/emineyetm/fake-news-detection-datasets)

It has two files:  
- `Fake.csv` – contains fake news  
- `True.csv` – contains real news  

Each file has:  
- `title` – headline of the article  
- `text` – the news content  
- `subject` – category or topic  
- `date` – date published  

---

## What This Project Does

- Cleans the news text (removes punctuation and common words)  
- Converts text to numbers using **TF-IDF**  
- Trains a **Logistic Regression** model to classify news  
- Shows **accuracy** and a **confusion matrix**  
- Lets you type your own news to check if it’s real or fake  

---

## How to Run

1. Put `Fake.csv` and `True.csv` in the `data/` folder  
2. Open `fake_news_detection.py` in Python or PyCharm  
3. Run the script:

```bash
python fake_news_detection.py
````

4. After training, you can test your own news:

```
Enter a news article (or type 'exit'):
```

Type a news article and press Enter. You will see:

* 🟢 This news looks REAL
* 🔴 This news looks FAKE

Type `exit` to quit.

---

## Example

```
Enter a news article (or type 'exit'): The government announced a new education plan.
🟢 This news looks REAL
```

---

## Requirements

* Python 3.8+
* Libraries: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`

Install all required packages:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

---

## Project Structure

```
Fake_News_Detector/
│
├── data/
│   ├── Fake.csv
│   └── True.csv
│
├── fake_news_detection.py
├── requirements.txt
└── README.md
```

---

## Learnings

* How to clean and process text
* How to convert text to numbers (TF-IDF)
* How to train and evaluate a machine learning model
* How to make an interactive news classifier

```

---


