# Dataset

`raw/Salary_Data.csv` - 6,704 rows, 6 columns: `Age, Gender, Education Level, Job Title, Years of Experience, Salary`. The file is not committed to this repository: download it from the Kaggle page below and save it at that path.

**Source:** the public Kaggle dataset "Salary_Data" by *mohithsairamreddy*
(https://www.kaggle.com/datasets/mohithsairamreddy/salary-data). The Kaggle page describes it as 6,704 data points collected from surveys, job-posting sites and other public sources.

**Notes:** the dataset's licence and original collection method are not stated, so the file is not redistributed here. The Kaggle description is not consistent about whether `Salary` is monthly or annual (the values look like annual amounts), so this project treats salaries as relative "dataset units".

**Known data-quality issues** (handled in `src/data_loader.py`, counts in `reports/data_cleaning.json`):
- Roughly three quarters of the rows are exact duplicates (only ~1,790 unique rows).
- 6 rows with missing values; 4 rows with implausible salaries (350-579).
- Inconsistent education labels ("Bachelor's" vs "Bachelor's Degree", "phD").
- 192 distinct job titles after whitespace clean-up, most with very few rows.
