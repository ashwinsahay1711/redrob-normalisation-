import math

# =========================================================
# SKILL ALIASES
# =========================================================

SKILL_ALIASES = {
    "python": "python",
    "pyhton": "python",
    "java": "java",
    "javascript": "javascript",
    "javascrpit": "javascript",
    "js": "javascript",
    "typescript": "typescript",
    "typescrpit": "typescript",
    "c++": "cpp",
    "cpp": "cpp",
    "r": "r",
    "kotlin": "kotlin",

    "machinelearning": "machine_learning",
    "machine learning": "machine_learning",
    "ml": "machine_learning",
    "sklearn": "machine_learning",

    "deeplearning": "deep_learning",
    "deep learning": "deep_learning",
    "deep-learning": "deep_learning",

    "tensorflow": "tensorflow",
    "pytorch": "pytorch",
    "keras": "keras",
    "nlp": "nlp",
    "bert": "bert",
    "xgboost": "xgboost",
    "feature engineering": "feature_engineering",
    "statistics": "statistics",
    "stats": "statistics",
    "regression": "regression",
    "clustering": "clustering",

    "data-viz": "data_visualization",
    "data visualization": "data_visualization",
    "data viz": "data_visualization",
    "matplotlib": "data_visualization",
    "tableau": "data_visualization",
    "power-bi": "data_visualization",
    "power bi": "data_visualization",
    "powerbi": "data_visualization",

    "pandas": "pandas",
    "numpy": "numpy",

    "react": "react",
    "reacts": "react",
    "reactjs": "react",
    "vue": "vue",
    "vue.js": "vue",
    "vuejs": "vue",
    "redux": "redux",
    "tailwind": "tailwind",
    "html/css": "html_css",
    "html css": "html_css",
    "html": "html_css",
    "css": "html_css",
    "jest": "jest",
    "graphql": "graphql",

    "node.js": "nodejs",
    "nodejs": "nodejs",
    "node js": "nodejs",
    "flask": "flask",
    "spring boot": "spring_boot",
    "springboot": "spring_boot",
    "rest api": "rest_api",
    "rest": "rest_api",
    "restapi": "rest_api",
    "microservices": "microservices",

    "sql": "sql",
    "mysql": "mysql",
    "mysq": "mysql",
    "postgresql": "postgresql",
    "postgres": "postgresql",
    "mongodb": "mongodb",
    "redis": "redis",

    "docker": "docker",
    "kubernetes": "kubernetes",
    "kubernates": "kubernetes",
    "k8s": "kubernetes",
    "ci/cd": "ci_cd",
    "cicd": "ci_cd",
    "ci cd": "ci_cd",
    "aws": "aws",

    "android": "android",
    "firebase": "firebase",

    "algorithms": "algorithms",
    "algoritms": "algorithms",
    "data structure": "data_structures",
    "data structures": "data_structures",
    "competitive programming": "competitive_programming",

    "ui/ux": "ui_ux",
    "ui ux": "ui_ux",
    "figma": "figma"
}

# =========================================================
# RESUME DATASET
# =========================================================

RAW_RESUMES = {
    "Arjun Sharma":
        "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning",

    "Priya Nair":
        "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS",

    "Rahul Gupta":
        "Java, Spring Boot, MySql, Microservices, Docker, kubernates",

    "Sneha Patel":
        "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib",

    "Vikram Singh":
        "C++, Algoritms, Data Structure, competitive programming, python",

    "Ananya Krishnan":
        "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD",

    "Karan Mehta":
        "Python, Sklearn, Xgboost, feature engineering, SQL, tableau",

    "Deepika Rao":
        "Java, Android, Kotlin, Firebase, REST, UI/UX, figma",

    "Aditya Kumar":
        "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest",

    "Meera Iyer":
        "python, R, statistics, ML, regression, clustering, Power-BI"
}

# =========================================================
# JOB DESCRIPTIONS
# =========================================================

JOB_DESCRIPTIONS = {
    "JD-1 ML Engineer": {
        "required": [
            "Python",
            "Machine Learning",
            "Deep Learning",
            "TensorFlow",
            "PyTorch",
            "SQL",
            "Data Visualization"
        ],
        "preferred": [
            "NLP",
            "BERT",
            "Feature Engineering",
            "Statistics"
        ]
    },

    "JD-2 Backend Engineer": {
        "required": [
            "Java",
            "Spring Boot",
            "MySQL",
            "PostgreSQL",
            "Microservices",
            "Docker",
            "Kubernetes"
        ],
        "preferred": [
            "REST API",
            "CI/CD",
            "Redis"
        ]
    },

    "JD-3 Frontend Engineer": {
        "required": [
            "JavaScript",
            "React",
            "Vue",
            "TypeScript",
            "REST API",
            "HTML/CSS"
        ],
        "preferred": [
            "Node.js",
            "GraphQL",
            "Redux",
            "Jest",
            "AWS"
        ]
    }
}

# =========================================================
# NORMALIZATION
# =========================================================

def normalize_skills(raw_skill_string):
    """
    Normalize comma-separated skills.
    """

    raw_skills = raw_skill_string.split(",")

    normalized = []

    for skill in raw_skills:
        skill = skill.strip().lower()

        if skill in SKILL_ALIASES:
            normalized.append(SKILL_ALIASES[skill])

    # remove duplicates while preserving order
    seen = set()
    unique = []

    for skill in normalized:
        if skill not in seen:
            seen.add(skill)
            unique.append(skill)

    return unique


def normalize_resume_dataset(resumes):
    """
    Normalize all resumes.
    """

    normalized_resumes = {}

    for name, skills in resumes.items():
        normalized_resumes[name] = normalize_skills(skills)

    return normalized_resumes

# =========================================================
# VOCABULARY
# =========================================================

def build_vocabulary(normalized_resumes):
    """
    Build shared vocabulary from resumes only.
    """

    vocabulary = set()

    for skills in normalized_resumes.values():
        for skill in skills:
            vocabulary.add(skill)

    return sorted(list(vocabulary))

# =========================================================
# DOCUMENT FREQUENCY
# =========================================================

def compute_document_frequency(normalized_resumes, vocabulary):
    """
    Compute document frequency for each skill.
    """

    df = {}

    for skill in vocabulary:

        count = 0

        for resume_skills in normalized_resumes.values():

            if skill in resume_skills:
                count += 1

        df[skill] = count

    return df

# =========================================================
# IDF
# =========================================================

def compute_idf(df, total_documents):
    """
    Compute IDF using:
    IDF = ln(N / df)
    """

    idf = {}

    for skill, frequency in df.items():
        idf[skill] = math.log(total_documents / frequency)

    return idf

# =========================================================
# TF-IDF
# =========================================================

def compute_tfidf_vectors(normalized_resumes, vocabulary, idf):
    """
    Compute TF-IDF vectors for resumes.
    """

    tfidf_vectors = {}

    for candidate, skills in normalized_resumes.items():

        vector = []

        total_skills = len(skills)

        for vocab_skill in vocabulary:

            if vocab_skill in skills:
                tf = 1 / total_skills
            else:
                tf = 0

            tfidf = tf * idf[vocab_skill]

            vector.append(tfidf)

        tfidf_vectors[candidate] = vector

    return tfidf_vectors

# =========================================================
# JOB DESCRIPTION VECTORS
# =========================================================

def build_jd_vector(jd_data, vocabulary):
    """
    Build binary JD vector.
    """

    combined_skills = (
        jd_data["required"] +
        jd_data["preferred"]
    )

    combined_string = ",".join(combined_skills)

    normalized_jd_skills = normalize_skills(combined_string)

    jd_set = set(normalized_jd_skills)

    vector = []

    for skill in vocabulary:

        if skill in jd_set:
            vector.append(1)
        else:
            vector.append(0)

    return normalized_jd_skills, vector

# =========================================================
# COSINE SIMILARITY
# =========================================================

def cosine_similarity(vector_a, vector_b):
    """
    Compute cosine similarity manually.
    """

    dot_product = 0

    for a, b in zip(vector_a, vector_b):
        dot_product += a * b

    magnitude_a = math.sqrt(sum(x * x for x in vector_a))
    magnitude_b = math.sqrt(sum(x * x for x in vector_b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0

    return dot_product / (magnitude_a * magnitude_b)

# =========================================================
# RANKING
# =========================================================

def rank_candidates(tfidf_vectors, jd_vector):
    """
    Rank candidates by cosine similarity.
    """

    scores = []

    for candidate, vector in tfidf_vectors.items():

        similarity = cosine_similarity(vector, jd_vector)

        scores.append(
            (candidate, round(similarity, 2))
        )

    # descending score
    # alphabetical tie-break
    scores.sort(key=lambda x: (-x[1], x[0]))

    return scores[:3]

# =========================================================
# MAIN
# =========================================================

def main():

    print("\nNORMALIZED RESUMES")
    print("=" * 60)

    normalized_resumes = normalize_resume_dataset(
        RAW_RESUMES
    )

    for candidate, skills in normalized_resumes.items():
        print(candidate, ":", skills)

    # -----------------------------------------------------

    vocabulary = build_vocabulary(normalized_resumes)

    print("\nVOCABULARY")
    print("=" * 60)

    print(vocabulary)

    # -----------------------------------------------------

    df = compute_document_frequency(
        normalized_resumes,
        vocabulary
    )

    print("\nDOCUMENT FREQUENCIES")
    print("=" * 60)

    for skill, freq in df.items():
        print(skill, ":", freq)

    # -----------------------------------------------------

    idf = compute_idf(
        df,
        len(normalized_resumes)
    )

    print("\nIDF VALUES")
    print("=" * 60)

    for skill, value in idf.items():
        print(skill, ":", round(value, 4))

    # -----------------------------------------------------

    tfidf_vectors = compute_tfidf_vectors(
        normalized_resumes,
        vocabulary,
        idf
    )

    print("\nTF-IDF VECTORS")
    print("=" * 60)

    for candidate, vector in tfidf_vectors.items():
        print(candidate)
        print([round(x, 4) for x in vector])
        print()

    # -----------------------------------------------------

    print("\nFINAL RANKINGS")
    print("=" * 60)

    for jd_name, jd_data in JOB_DESCRIPTIONS.items():

        normalized_jd_skills, jd_vector = build_jd_vector(
            jd_data,
            vocabulary
        )

        print(f"\n{jd_name}")
        print("-" * 40)

        print("Normalized JD Skills:")
        print(normalized_jd_skills)

        print("\nTop Candidates:")

        top_candidates = rank_candidates(
            tfidf_vectors,
            jd_vector
        )

        for rank, (candidate, score) in enumerate(top_candidates, start=1):

            print(
                f"{rank}. {candidate} -> {score}"
            )

# =========================================================

if __name__ == "__main__":
    main()