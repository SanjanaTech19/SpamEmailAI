import requests
import zipfile
import os

def download_and_extract(url, extract_to='data'):
    if not os.path.exists(extract_to):
        os.makedirs(extract_to)

    zip_path = os.path.join(extract_to, 'smsspamcollection.zip')
    
    # Download
    print(f"Downloading dataset from {url}...")
    response = requests.get(url, stream=True)
    if response.status_code == 200:
        with open(zip_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print("Download complete.")
        
        # Extract
        print("Extracting dataset...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        print(f"Extraction complete. Data is ready in the '{extract_to}/' folder.")
    else:
        print(f"Failed to download dataset. Status code: {response.status_code}")

if __name__ == '__main__':
    UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
    download_and_extract(UCI_URL)
