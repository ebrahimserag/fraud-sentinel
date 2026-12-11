"""Download the Kaggle Credit Card Fraud dataset (mlg-ulb/creditcardfraud).

The dataset is the one published on Kaggle as "Credit Card Fraud Detection"
(284,807 transactions, 492 frauds). Kaggle requires a signed-in account to
serve the file, so this script pulls the same file from a public mirror.
Only train.py needs the CSV; the app ships with the trained artifacts.
"""
import sys, urllib.request

URLS = [
    "https://raw.githubusercontent.com/nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv",
]
OUT = "creditcard.csv"

def main():
    for url in URLS:
        try:
            print("downloading", url)
            urllib.request.urlretrieve(url, OUT)
            print("saved", OUT)
            return
        except Exception as exc:
            print("failed:", exc)
    sys.exit("could not download the dataset")

if __name__ == "__main__":
    main()
