# Information Retrieval (IR) Course Projects
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/cd1e6b90-0c19-4b1a-85e8-d16ec849cb04" />

## 📚 Course Content
 
This course introduces the fundamental concepts, techniques, and tools used to build modern Information Retrieval (IR) systems, from traditional keyword-based search to modern semantic search approaches.

The course covers the following topics:

### 1. Web Crawling
- Understanding web crawling and its role in Information Retrieval.
- Extracting content from web pages.
- Building a basic web crawler.
- Collecting and preparing documents for indexing.

### 2. Text Preprocessing
- **Tokenization:** Splitting text into individual tokens (words or terms).
- **Stop Words Removal:** Removing common words that contribute little to retrieval effectiveness.
- **Stemming:** Reducing words to their root forms using:
  - Porter Stemmer
  - Snowball Stemmer
  - Lancaster Stemmer
- **Lemmatization:** Reducing words to their dictionary base forms using:
  - NLTK
  - spaCy

### 3. Document Representation
- Understanding terms and documents.
- Building a Term-Document Matrix.
- Representing documents using numerical vectors.
- Understanding document-term relationships.

### 4. Inverted Index
- Understanding the inverted index data structure.
- Building an inverted index.
- Mapping terms to the documents in which they appear.
- Using inverted indexes to improve search efficiency.

### 5. TF-IDF (Term Frequency–Inverse Document Frequency)
- Understanding Term Frequency (TF).
- Understanding Inverse Document Frequency (IDF).
- Calculating TF-IDF weights.
- Representing documents and queries using TF-IDF vectors.

### 6. Cosine Similarity
- Understanding vector similarity.
- Calculating cosine similarity between query and document vectors.
- Ranking documents according to their relevance to a query.
- Implementing a basic keyword-based search engine.

### 7. Semantic Search Using Sentence Transformers
- Understanding the difference between keyword-based search and semantic search.
- Introduction to text embeddings.
- Generating sentence and document embeddings using Sentence Transformers.
- Performing semantic similarity search.
- Exploring pretrained embedding models.

### 8. Vector Databases – ChromaDB
- Introduction to vector databases.
- Storing and managing document embeddings.
- Creating collections and adding documents.
- Performing similarity searches using ChromaDB.
- Building a semantic search system using a vector database.

### 9. Information Retrieval System Evaluation
- Understanding the importance of evaluating retrieval systems.
- Precision and Recall.
- F1-Score.
- Mean Average Precision (MAP).
- Mean Reciprocal Rank (MRR).
- Normalized Discounted Cumulative Gain (NDCG).
- Comparing traditional keyword-based and semantic retrieval approaches.

---

### 🛠️ Technologies and Tools

Students will gain practical experience with the following technologies:

- **Python:** Main programming language.
- **NLTK:** Text preprocessing and stemming.
- **spaCy:** Linguistic processing and lemmatization.
- **Scikit-learn:** TF-IDF and similarity calculations.
- **Sentence Transformers:** Generating semantic embeddings.
- **ChromaDB:** Vector storage and similarity search.
- **BeautifulSoup:** Web scraping and content extraction.

### 🎓 Expected Learning Outcomes

By the end of this course, students should be able to:

1. Collect and preprocess textual data from different sources.
2. Implement classical text processing and normalization techniques.
3. Represent documents using term-based numerical representations.
4. Build an inverted index for efficient document retrieval.
5. Implement a keyword-based search engine using TF-IDF and cosine similarity.
6. Develop semantic search systems using sentence embeddings.
7. Store and retrieve vector embeddings using ChromaDB.
8. Evaluate and compare Information Retrieval systems using standard evaluation metrics.

### 💡 Final Project

Students are expected to apply the concepts covered in this course to develop an Information Retrieval project. Projects should demonstrate practical implementation, proper documentation, and an understanding of the underlying retrieval techniques.

## 📂 Repository Structure

Each Team should create a separate folder inside the `Projects` directory.

```text
IR-Projects/
│
├── README.md
│
└── Projects/
    ├── Team-Name-1/
    │   ├── README.md
    │   ├── src/
    │   └── requirements.txt
    │
    ├── Team-Name-2/
    │   ├── README.md
    │   ├── src/
    │   └── requirements.txt
    │
    └── ...
```

## 🚀 How to Submit Your Project

Students are welcome to contribute their projects by following these steps:

1. **Fork this repository:** Click the Fork button at the top of this GitHub page to create your own copy.

2. **Clone your fork:**

   ```bash
   git clone https://github.com/YOUR-USERNAME/IR-Student-Projects.git
   ```

3. **Create your project folder:** Navigate to the `Projects` directory and create a folder using your name or project name.

4. **Add your project files:** Include your source code, documentation, required dependencies, and any other relevant resources.

5. **Create a Pull Request:** Push your changes to your fork and open a Pull Request to the original repository.

6. **Wait for review:** Your submission will be reviewed before being merged into the main repository.

## 📝 Project Documentation Requirements

Each project must include a `README.md` file containing:

- **Project Title**
- **Student Name(s)**
- **Project Description**
- **Technologies and Tools Used**
- **How to Run the Project**
- **Screenshots or Demonstration** (if applicable)

## 📌 Contribution Guidelines

- Each student or team should submit their project in a separate folder.
- Do not modify or delete other students' projects.
- Follow the recommended folder structure.
- Ensure that your code is organized and properly documented.
- Do not upload passwords, API keys, private information, or datasets you do not have permission to share.
- Make sure your project runs correctly before submitting a Pull Request.
- Give your Pull Request a meaningful title describing your project.

## 🤝 Acknowledgment

Thank you to all students who contribute to this repository and help build a shared collection of practical Information Retrieval projects.

**Learn, Build, Share!** 🚀
