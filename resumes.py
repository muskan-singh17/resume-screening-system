import os
import PyPDF2
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Job Description
job_description = """
Looking for a candidate with skills in Python, SQL, Data Analysis,
Machine Learning, Statistics, and Data Visualization.
"""

# Folder containing resumes
resume_folder = "resumes"

# Function to read PDF safely
def extract_text_from_pdf(file_path):
    text = ""
    with open(file_path, "rb") as file:
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            text += page.extract_text() or ""
    return text


resume_scores = []

# Read all resumes
for file in os.listdir(resume_folder):
    if file.endswith(".pdf"):
        path = os.path.join(resume_folder, file)

        resume_text = extract_text_from_pdf(path)

        documents = [resume_text, job_description]

        vectorizer = TfidfVectorizer()
        matrix = vectorizer.fit_transform(documents)

        similarity = cosine_similarity(matrix)

        score = similarity[0][1] * 100

        resume_scores.append((file, score))


# Sort resumes by score
resume_scores.sort(key=lambda x: x[1], reverse=True)

print("\nResume Screening Results\n")

# Print all resumes
for file, score in resume_scores:
    print(file, "-> Match Score:", round(score, 2), "%")


# Top 3 Candidates
print("\nTop 3 Best Candidates:\n")

top_candidates = resume_scores[:3]

for file, score in top_candidates:
    print(file, "-> Match Score:", round(score, 2), "%")


# Best Candidate
best_resume = resume_scores[0]

print("\nBest Candidate Selected:")
print(best_resume[0], "->", round(best_resume[1], 2), "% match")


# Graph Visualization
files = [x[0] for x in resume_scores]
scores = [x[1] for x in resume_scores]

plt.bar(files, scores)

plt.xlabel("Resumes")
plt.ylabel("Match Score")
plt.title("Resume Screening Results")

plt.xticks(rotation=45)

plt.show()
