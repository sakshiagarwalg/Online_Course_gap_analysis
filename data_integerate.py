import pandas as pd
import numpy as np
import os
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight

## Reading coursera & udemy csv files
df_c=pd.read_csv(r"C:/Users\HP DV2053TU\Downloads\Coursera_udemy_project\coursera_data.csv")
df_u=pd.read_csv(r"C:/Users\HP DV2053TU\Downloads\Coursera_udemy_project\udemy_courses.csv")
df_c1=df_c.copy()
df_u1=df_u.copy()
df_c2=df_c1.drop('Unnamed: 0', axis=1)
df_c2=df_c2.rename(columns={'course_difficulty': 'difficulty', 'course_students_enrolled': 'students_enrolled'})
#df_c2['course_Certificate_type'].unique()
def map_price(cert_type):
    if pd.isna(cert_type):
        return "NA"
    s = str(cert_type).lower()
    if "free" in s or "audit" in s:
        return 0
    elif "specialization" in s or "professional" in s or "certificate" in s or "course" in s:
        return 5000   # assume ~₹5k avg paid program
    elif "degree" in s or "master" in s:
        return 30000  # assume ₹30k+ for degrees
    else:
        return "NA"
df_c2['price']=df_c2['course_Certificate_type'].apply(map_price)

#df_c2.columns.tolist()

df_u2=df_u1.drop(['course_id','published_timestamp','num_lectures','url'], axis=1)

#df_u2['subject'].unique()
df_u2=df_u2.rename(columns={'level':'difficulty','num_subscribers':'students_enrolled'})
df_u2=df_u2.drop(['is_paid'], axis=1)
df_u2=df_u2.dropna(subset=['course_title','subject'])
df_c2=df_c2.dropna(subset='course_title')
coursera=pd.DataFrame(df_c2['course_title'])
udemy=pd.DataFrame(df_u2[['course_title','subject']])
#print(udemy)

# ---------------- helpers ----------------
def clean_title(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.lower()
    s = re.sub(r"http\S+|www\.\S+", " ", s)          # URLs
    s = re.sub(r"[\d]+", " ", s)                      # numbers (keep if you think 101/102 matter)
    s = re.sub(r"[^\w\s#+/.-]", " ", s)               # keep C++, C#, Node.js-ish tokens
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s

# keyword fallback (transparent, adjustable)
DS_KEYS = [
    "data science","machine learning","deep learning","ai","artificial intelligence",
    "analytics","analysis","statistics","python","r programming","pandas","numpy",
    "sql","power bi","tableau","big data","spark","nlp","computer vision"
]
FIN_KEYS = [
    "finance","financial","investment","investing","valuation","accounting","economics",
    "equity","portfolio","risk","derivatives","trading","banking","cfa"
]
SOFT_KEYS = [
    "soft skills","communication","presentation","leadership","negotiation",
    "public speaking","teamwork","time management","interview","writing","speaking"
]
WEBDEV_KEYS = ["web development","javascript","react","node","frontend","backend","full stack","html","css","django","flask","angular","vue"]

def keyword_fallback(title: str) -> str:
    t = (title or "").lower()
    if any(k in t for k in DS_KEYS): return "Data Science"
    if any(k in t for k in FIN_KEYS): return "Business Finance"
    if any(k in t for k in SOFT_KEYS): return "Soft Skills"
    if any(k in t for k in WEBDEV_KEYS): return "Web Development"
    return "Other"

def build_pipeline():
    vect = TfidfVectorizer(
        preprocessor=clean_title,
        ngram_range=(1,2),
        min_df=2,
        max_df=0.9,
        sublinear_tf=True
    )
    # class-weighted LR for imbalance; saga handles multinomial + L1/L2 if you want
    clf = LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        multi_class="auto",
        n_jobs=None  # set to None for determinism
    )
    return Pipeline([("tfidf", vect), ("clf", clf)])

# macro mapping to your 3 buckets (adjust as you like)
MACRO_MAP = {
    "Business Finance": "Finance/Investing",
    "Finance": "Finance/Investing",
    "Accounting": "Finance/Investing",
    "Web Development": "Web Dev",     
    "Graphic Design": "Web Dev",
    "Musical Instruments": "Soft Skills",
    "Data Science": "Data Science",
    "Machine Learning": "Data Science",
    "Deep Learning": "Data Science",
    "Other": "Other",
}

# collapse very rare Udemy classes to "Other" to stabilize training
min_class_size = 150
vc = udemy["subject"].value_counts()
rare_labels = set(vc[vc < min_class_size].index)
udemy["subject_c"] = udemy["subject"].where(~udemy["subject"].isin(rare_labels), "Other")

X = udemy["course_title"].astype(str)
y = udemy["subject_c"].astype(str)

# compute explicit class weights (not strictly needed since we used 'balanced')
classes = np.unique(y)
weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
cw = {c: w for c, w in zip(classes, weights)}

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

pipe = build_pipeline()
pipe.fit(Xtr, ytr)

# evaluate
yhat = pipe.predict(Xte)
print(classification_report(yte, yhat, digits=3))

# ---------------- predict Coursera with confidence threshold + fallback ----------------
# scikit LR: use predict_proba to get confidences
proba = pipe.predict_proba(coursera["course_title"].astype(str))
pred_idx = proba.argmax(axis=1)
pred_label = pipe.classes_[pred_idx]
pred_conf = proba.max(axis=1)

# threshold; if low confidence, use keyword fallback
THRESH = 0.60  # tune: 0.55–0.70 often good
fallback_labels = [
    keyword_fallback(t)
    for t in coursera["course_title"].astype(str).tolist()
]
final_label = [
    pl if pc >= THRESH else fb
    for pl, pc, fb in zip(pred_label, pred_conf, fallback_labels)
]

coursera["pred_subject"] = final_label
coursera["pred_confidence"] = pred_conf
coursera["macro_subject"] = coursera["pred_subject"].map(MACRO_MAP).fillna("Other")

# save predictions
coursera[["course_title","pred_subject","pred_confidence","macro_subject"]].to_csv(
    "coursera_subject_predictions.csv", index=False
)
print("✅ Wrote coursera_subject_predictions.csv")

# (optional) inspect low-confidence cases for quick QA
low_conf = coursera[coursera["pred_confidence"] < THRESH].head(50)

# ---------------- integrate Coursera + Udemy ----------------

# Standardize Coursera with predictions
coursera_std = df_c2.copy()
coursera_std["platform"] = "Coursera"
coursera_std["difficulty"] = coursera_std.get("difficulty", "")
coursera_std["students_enrolled"] = pd.to_numeric(coursera_std.get("students_enrolled", np.nan), errors="coerce")
coursera_std["rating"] = pd.to_numeric(coursera_std.get("course_rating", np.nan), errors="coerce")
coursera_std["num_reviews"] = np.nan   # not available in your coursera dataset
coursera_std["price_text"] = coursera_std["course_Certificate_type"]
coursera_std["price_inr"] = coursera_std["price"]
coursera_std["subject"] = coursera["pred_subject"]
coursera_std["macro_subject"] = coursera["macro_subject"]

# Standardize Udemy
udemy_std = df_u2.copy()
udemy_std["platform"] = "Udemy"
udemy_std["rating"] = np.nan   # Udemy dataset you loaded didn’t have ratings column
udemy_std["num_reviews"] = pd.to_numeric(udemy_std.get("num_reviews", np.nan), errors="coerce")
udemy_std["price_text"] = udemy_std["price"].astype(str)
udemy_std["price_inr"] = pd.to_numeric(
    udemy_std["price"].replace("Free", 0).replace("free", 0), errors="coerce"
)
udemy_std["subject"] = udemy_std["subject"]
udemy_std["macro_subject"] = udemy_std["subject"].map(MACRO_MAP).fillna("Other")

# Align columns for concat
common_cols = [
    "platform","course_title","difficulty","students_enrolled","rating",
    "num_reviews","price_text","price_inr","subject","macro_subject"
]

coursera_std = coursera_std.rename(columns={"course_title":"course_title"})[common_cols]
udemy_std = udemy_std.rename(columns={"course_title":"course_title"})[common_cols]

# Concatenate
combined = pd.concat([coursera_std, udemy_std], ignore_index=True)

#print(combined['platform'].unique())

# get folder where the script is located
BASE_DIR = r"C:\Users\HP DV2053TU\Downloads\Coursera_udemy_project"
OUT_PATH = os.path.join(BASE_DIR, "combined_courses.csv")

#print(OUT_PATH)

# Save combined dataset
combined.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
print(f"Combined dataset saved: {len(combined)} rows → combined_courses.csv")
#print("Saved to:", os.path.abspath("combined_courses.csv"))












