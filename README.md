<h1 align="center">Customer Segmentation Using Machine Learning</h1>

<h3 align="center">Customer Segmentation | K-Means Clustering | RFM Analysis | Python</h3>

<p align="center">
  A Machine Learning project that analyzes customer behavior, identifies meaningful customer segments, and evaluates customer loyalty using clustering techniques.
</p>

---

## About the Project

Customer Segmentation is the process of dividing customers into different groups based on their characteristics, spending patterns, and purchasing behavior.

This project implements two major approaches:

1. **Mall Customer Segmentation:** Identifies customer groups based on gender, age, annual income, and spending score using K-Means clustering.
2. **Customer Loyalty Analysis:** Uses RFM (Recency, Frequency, Monetary) analysis to understand purchasing behavior and classify customers into different loyalty categories.

The project demonstrates how Machine Learning and Data Analysis can help businesses understand their customers, identify purchasing patterns, and make better marketing decisions.

## Project Objectives

- Analyze customer purchasing behavior.
- Identify meaningful customer segments.
- Apply unsupervised Machine Learning techniques.
- Understand customer loyalty using RFM analysis.
- Visualize customer groups and their characteristics.
- Evaluate clustering performance.
- Generate useful insights from customer data.

## Key Features

- Customer data preprocessing and cleaning.
- Exploratory Data Analysis (EDA).
- K-Means clustering for customer segmentation.
- Silhouette score evaluation for cluster selection.
- RFM-based customer loyalty analysis.
- Customer classification into Platinum, Gold, Silver, and Bronze categories.
- PCA-based cluster visualization.
- Data visualization using Matplotlib and Seaborn.
- Exporting customer segmentation results.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning algorithms |
| Jupyter Notebook | Data analysis and experimentation |

## Algorithms and Techniques

### 1. K-Means Clustering

K-Means is an unsupervised Machine Learning algorithm used to divide data into groups based on similarities between data points.

In this project, K-Means is used to segment mall customers based on:

- Gender
- Age
- Annual Income
- Spending Score

The algorithm groups customers into clusters with similar characteristics.

The Silhouette Score is used to evaluate clustering quality and help select an appropriate number of clusters.

### 2. RFM Analysis

RFM analysis is a customer segmentation technique that evaluates purchasing behavior using three important metrics:

- **Recency:** How recently a customer made a purchase.
- **Frequency:** How frequently a customer makes purchases.
- **Monetary:** How much money a customer spends.

Based on RFM scores, customers are classified into different loyalty categories:

- Platinum
- Gold
- Silver
- Bronze

K-Means clustering is also applied to scaled RFM features to identify customer groups based on purchasing behavior.

### 3. Principal Component Analysis (PCA)

PCA is a dimensionality reduction technique used to transform high-dimensional data into fewer dimensions while retaining important information.

In this project, PCA is used to visualize customer clusters and understand the distribution of different customer segments.

## Datasets

This project uses two datasets:

| Dataset | Description |
|---|---|
| `Mall_Customers.csv` | Contains customer demographics, annual income, and spending scores. |
| `RetailData.csv` | Contains retail transaction information used for RFM analysis. |

Both datasets are available in the `data/` directory.

## Project Structure

```text
Customer-Segmentation-Using-ML/
│
├── data/
│   ├── Mall_Customers.csv
│   └── RetailData.csv
│
├── docs/
│   ├── report.pdf
│   └── report.docx
│
├── notebooks_original/
│   ├── Customer_Segmentation.ipynb
│   ├── Customer_Segmentation_to_identify_Loyal_Customers.ipynb
│   └── Customer_Segmentation_to_identify_Loyal_Customers.py
│
├── outputs/
│
├── screenshots/
│   ├── model-comparison-1.webp
│   ├── model-comparison-2.webp
│   └── model-comparison-3.webp
│
├── mall_segmentation.py
├── rfm_loyalty.py
├── requirements.txt
└── README.md
```

## Project Screenshots

The following screenshots demonstrate the model comparison and customer segmentation analysis.

### Screenshot 1 – Model Comparison

![Model Comparison 1](./screenshots/model-comparison-1.webp)

### Screenshot 2 – Model Comparison

![Model Comparison 2](./screenshots/model-comparison-2.webp)

### Screenshot 3 – Model Comparison

![Model Comparison 3](./screenshots/model-comparison-3.webp)

## Installation and Setup

Follow these steps to run the project locally.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Santhoshini309/Customer-Segmentation-Using-ML.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Customer-Segmentation-Using-ML
```

### Step 3: Install Required Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run Mall Customer Segmentation

```bash
python mall_segmentation.py
```

### Step 5: Run RFM Loyalty Analysis

```bash
python rfm_loyalty.py
```

## Project Outputs

The scripts generate analysis results and visualizations inside the `outputs/` directory.

Expected outputs include:

- Customer segment visualizations.
- Silhouette score analysis.
- Customer segment profiles.
- Customer records with assigned cluster labels.
- RFM analysis results.
- Customer loyalty classifications.

## Current Limitations

- The project uses offline datasets.
- It does not include a web-based application.
- It does not use a database.
- Neural-network-based prediction is not implemented in the current source code.
- Customer churn prediction is not implemented in the current source code.

## Future Enhancements

- Develop an interactive customer segmentation dashboard.
- Integrate a database for customer information.
- Explore additional clustering algorithms.
- Implement customer churn prediction.
- Deploy the project as a web application.
- Add interactive data visualization.
- Extend customer analysis using larger datasets.

## Learning Outcomes

Through this project, I gained practical experience in:

- Python programming.
- Data preprocessing and Exploratory Data Analysis.
- Unsupervised Machine Learning.
- K-Means clustering.
- RFM-based customer analysis.
- Principal Component Analysis.
- Data visualization.
- Customer behavior analysis.
- Evaluating clustering performance.

## Developer Details

**Santhoshini Poladi**

Aspiring Java Full Stack Developer | Data Science Enthusiast

### Education

**B.Tech – Computer Science and Engineering (Data Science)**

Malla Reddy College of Engineering, Hyderabad  
Graduation: 2026

### Technical Skills

- **Programming Languages:** Java, Python, JavaScript
- **Frontend:** HTML, CSS, React
- **Backend:** JDBC, Servlets, JSP, Hibernate, Spring, Spring Boot
- **Database:** SQL
- **Data Science:** Pandas, NumPy, Scikit-learn, Machine Learning
- **Tools:** Git, GitHub, VS Code, Jupyter Notebook

### Experience

**Java Full Stack Developer Intern/Trainee – JSpiders**

- Learning Java Full Stack Development.
- Working with Core Java, JDBC, Servlets, JSP, Hibernate, Spring, and Spring Boot.

**Full Stack Development Intern – CodeAlpha**

- Developed responsive web applications using HTML, CSS, and JavaScript.
- Worked on CRUD operations and frontend-backend integration.
- Practiced debugging and version control using Git and GitHub.

### Connect With Me

- **GitHub:** [Santhoshini309](https://github.com/Santhoshini309)
- **LinkedIn:** [Santhoshini Poladi](https://www.linkedin.com/in/santhoshini-poladi/)
- **Email:** santhoshinipoladi309@gmail.com

---

<p align="center">
  <strong>Thank you for visiting my project!</strong>
</p>

<p align="center">
  If you find this project interesting, feel free to explore the repository.
</p>
