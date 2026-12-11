# ---- 1. DATA (Kaggle, via the stored API token) ------------------------------
token = None
try:
    from google.colab import userdata
    token = userdata.get("KAGGLE_API_TOKEN")
    print("kaggle secret loaded:", bool(token))
except Exception as e:
    print("no colab secret:", type(e).__name__, e)

DATA_URL = "https://www.kaggle.com/api/v1/datasets/download/mlg-ulb/creditcardfraud"
MIRROR   = "https://raw.githubusercontent.com/nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv"
CSV = "/content/creditcard.csv"
ok = False

if token and not token.strip().startswith("{"):
    try:
        import requests
        with requests.get(DATA_URL, headers={"Authorization": f"Bearer {token}"}, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open("/content/kaggle_dl.zip", "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        print("downloaded from kaggle:", os.path.getsize("/content/kaggle_dl.zip"), "bytes")
        zipfile.ZipFile("/content/kaggle_dl.zip").extractall("/content")
        ok = os.path.exists(CSV)
    except Exception as e:
        print("kaggle api failed:", type(e).__name__, e)

if not ok and token and token.strip().startswith("{"):
    try:
        os.makedirs("/root/.kaggle", exist_ok=True)
        open("/root/.kaggle/kaggle.json", "w").write(token)
        os.chmod("/root/.kaggle/kaggle.json", 0o600)
        !kaggle datasets download -d mlg-ulb/creditcardfraud -p /content --unzip
        ok = os.path.exists(CSV)
    except Exception as e:
        print("kaggle cli failed:", type(e).__name__, e)

if not ok:
    import urllib.request
    print("using the public mirror of the same Kaggle file")
    urllib.request.urlretrieve(MIRROR, CSV)
print("dataset file:", os.path.getsize(CSV), "bytes")
