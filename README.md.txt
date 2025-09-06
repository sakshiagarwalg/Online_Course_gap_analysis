## 🎯 Objective

Standardize and enrich online course data by deriving subject categories for Coursera courses (which lack them) using machine learning trained on Udemy’s labeled data.

## 🔑 Key Features

- Data Integration: Combined Kaggle datasets from Coursera and Udemy into one schema.

- Data Cleaning: Converted enrollment strings like 2.3k, 15k, 1.2M → integers. 
		 Normalized price information; derived Coursera price proxies from certificate type.

- Subject Classification: Used TF-IDF Vectorization on course titles.
			  Trained Logistic Regression on Udemy’s labeled data.
			  Predicted subject categories for Coursera.
			  Added keyword-based fallback rules to improve reliability.

Output: A unified dataset with consistent columns across platforms (title, platform, rating, enrollments, price, difficulty, and subject).
---

## 🛠 Tech Stack

- Python (pandas, numpy, regex)
- scikit-learn (TF-IDF, Logistic Regression)
---

## 🧑‍💻 What We Tried (Scraping Attempts)
Before switching to Kaggle datasets, we attempted **direct scraping**:

- **Coursera**
  - Tried `requests + BeautifulSoup`: blocked due to dynamic JS rendering.
  - Tried `Selenium`: worked briefly but resulted in *invalid session ID* errors, IP throttling, and inconsistent loads.
  - Coursera’s site structure + Cloudflare protections made scraping unreliable.

- **Udemy**
  - Attempted `Selenium` and scraping with `webscraper.io` / `Instant Data Scraper` extensions.
  - Some data was extractable, but pagination and hidden AJAX calls made it incomplete.
  - Eventually switched to Kaggle’s exported dataset.

- **UpGrad & Simplilearn**
  - Sitemap scraping yielded almost zero usable links.
  - Pages were heavily protected and session-based.

🚧 Challenges & Learnings

Scraping Attempts: Tried to scrape Coursera, Udemy, UpGrad, and Simplilearn via requests, BeautifulSoup, Selenium, and browser extensions — blocked by dynamic JS rendering & anti-bot protections.

Pivot: Switched to Kaggle datasets for reproducibility and focus on data cleaning + ML classification.

Messy Formats: Enrollment values were shorthand (e.g., 2.3k), requiring a custom parser.---

---

## 📁 Deliverables

- data_integration.py → pipeline for cleaning + classification.

- combined_courses.csv → integrated dataset with Coursera subjects predicted.

- coursera_subject_predictions.csv → Coursera-only predictions.

## 🚀 Next Steps

- Perform deeper exploratory analysis (subject vs. enrollments, price bands).

- Extend classification with more advanced NLP models (e.g., SVM, transformers).

- Visualize results in Power BI / Tableau dashboards.

