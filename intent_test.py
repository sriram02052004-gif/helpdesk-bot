from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
DATA = {
    "academics": ["what is the syllabus", "when are the semester exams", "minimum attendance required",
                  "how is internal mark calculated", "arrear exam rules", "exam timetable"],
    "placement": ["which companies visit for placement", "placement eligibility", "average salary package",
                  "when does campus recruitment start", "interview training", "internship opportunities"],
    "fees": ["what is the tuition fee", "last date to pay fees", "scholarship details",
             "fee concession", "how to pay fees online", "fee refund policy"],
    "hostel": ["hostel admission process", "hostel fees per year", "mess timing",
               "hostel rules and curfew", "room allotment", "visitors allowed in hostel"],
    "general": ["where is the college located", "who is the principal", "college contact number",
                "library timing", "sports facilities", "bus transport facility"],
}
texts, labels = [], []
for label, questions in DATA.items():
    texts += questions
    labels += [label] * len(questions)
model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=1000))
model.fit(texts, labels)
for q in ["how much is the hostel fee", "which companies come for campus placement", "when is the exam"]:
    print(q, "->", model.predict([q])[0])
