import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Sample resumes
resumes = {
    "Candidate": ["Alice", "Bob", "Charlie", "David"],
    "Resume": [
        "Python Machine Learning Data Analysis SQL",
        "Java Web Development Spring Boot",
        "Python Data Science Deep Learning NLP",
        "SQL Database Management Excel Reporting"
    ]
}

# Job description
job_description = "Python Machine Learning Data Science SQL"

# Convert to DataFrame
df = pd.DataFrame(resumes)

# Combine job description with resumes
documents = [job_description] + df["Resume"].tolist()

# Convert text into vectors
vectorizer = CountVectorizer()
vectors = vectorizer.fit_transform(documents)

# Calculate similarity
similarity = cosine_similarity(vectors[0:1], vectors[1:]).flatten()

# Add scores
df["Match Score"] = similarity * 100

# Rank candidates
df = df.sort_values(by="Match Score", ascending=False)

# Required skills
required_skills = set(job_description.lower().split())

# Skill gap identification
def find_missing_skills(resume):
    candidate_skills = set(resume.lower().split())
    missing = required_skills - candidate_skills
    return ", ".join(missing)

df["Missing Skills"] = df["Resume"].apply(find_missing_skills)

# Display results
print("Resume Screening Results")
print(df[["Candidate", "Match Score", "Missing Skills"]])

# Best candidate
best_candidate = df.iloc[0]
print("\nTop Ranked Candidate:")
print(best_candidate["Candidate"])
print("Score:", round(best_candidate["Match Score"], 2))