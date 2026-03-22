import os
import PyPDF2
import tkinter as tk
import matplotlib.pyplot as plt
from tkinter import filedialog
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

resume_folder = "resumes"

uploaded_files = []

def extract_text_from_pdf(file_path):
    text = ""
    with open(file_path, "rb") as file:
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            text += page.extract_text() or ""
    return text


def upload_resume():

    files = filedialog.askopenfilenames(filetypes=[("PDF files","*.pdf")])

    for file in files:
        uploaded_files.append(file)

    result_text.insert(tk.END,"\nResumes Uploaded Successfully\n")


def screen_resumes():

    job_description = job_box.get("1.0", tk.END)

    resume_scores = []

    files_to_scan = uploaded_files

    if not files_to_scan:
        files_to_scan = [os.path.join(resume_folder,f) for f in os.listdir(resume_folder) if f.endswith(".pdf")]

    for path in files_to_scan:

        resume_text = extract_text_from_pdf(path)

        documents = [resume_text, job_description]

        vectorizer = TfidfVectorizer()
        matrix = vectorizer.fit_transform(documents)

        similarity = cosine_similarity(matrix)

        score = similarity[0][1] * 100

        name = os.path.basename(path)

        resume_scores.append((name, score))

    resume_scores.sort(key=lambda x: x[1], reverse=True)

    result_text.delete(1.0, tk.END)

    result_text.insert(tk.END,"Resume Screening Results\n\n")

    for file,score in resume_scores:
        result_text.insert(tk.END,f"{file} -> {round(score,2)}%\n")

    result_text.insert(tk.END,"\nTop 3 Candidates\n\n")

    for file,score in resume_scores[:3]:
        result_text.insert(tk.END,f"{file} -> {round(score,2)}%\n")

    best = resume_scores[0]

    result_text.insert(tk.END,f"\nBest Candidate: {best[0]} -> {round(best[1],2)}%\n")

    files = [x[0] for x in resume_scores]
    scores = [x[1] for x in resume_scores]

    plt.bar(files,scores)
    plt.xlabel("Resumes")
    plt.ylabel("Match Score")
    plt.title("Resume Screening Results")
    plt.xticks(rotation=45)
    plt.show()


window = tk.Tk()
window.title("AI Resume Screening System")
window.geometry("700x600")

title = tk.Label(window,text="AI Resume Screening System",font=("Arial",18))
title.pack(pady=10)

label = tk.Label(window,text="Enter Job Description")
label.pack()

job_box = tk.Text(window,height=5,width=70)
job_box.pack(pady=5)

upload_btn = tk.Button(window,text="Upload Resume",command=upload_resume)
upload_btn.pack(pady=5)

screen_btn = tk.Button(window,text="Screen Resumes",command=screen_resumes)
screen_btn.pack(pady=5)

result_text = tk.Text(window,height=20,width=80)
result_text.pack(pady=10)

window.mainloop()
