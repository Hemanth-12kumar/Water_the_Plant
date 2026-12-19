
import os
import zipfile
import hashlib
import pandas as pd
from PIL import Image

#Extract ZIP
zip_path =r"C:\Users\heman\Downloads\Soil Moisture.v1i.folder.zip"
extract_path = "train"

os.makedirs(extract_path, exist_ok=True)

with zipfile.ZipFile(zip_path, "r") as zip_ref:
    zip_ref.extractall(extract_path)

#Load image paths and labels

data = []

valid_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

for root, dirs, files in os.walk(extract_path):

    for file in files:

        if file.lower().endswith(valid_extensions):

            image_path = os.path.join(root, file)

            # Label is the immediate parent folder
            label = os.path.basename(root)

            data.append({
                "image_path": image_path,
                "label": label
            })

df = pd.DataFrame(data)

print("Total images:", len(df))

# 3. Verify images and get metadata
valid_data = []
corrupted_images = []

for image_path in df["image_path"]:

    try:
        with Image.open(image_path) as img:

            img.verify()

        # Reopen after verify
        with Image.open(image_path) as img:

            width, height = img.size
            image_format = img.format

        valid_data.append({
            "image_path": image_path,
            "label": label,
            "width": width,
            "height": height,
            "format": image_format
        })

    except Exception:
        corrupted_images.append(image_path)

df = pd.DataFrame(valid_data)

print("Valid images:", len(df))
print("Corrupted images:", len(corrupted_images))
#Detect exact duplicates
def image_hash(path):

    with open(path, "rb") as f:

        return hashlib.md5(f.read()).hexdigest()

df["hash"] = df["image_path"].apply(image_hash)

df = df.drop_duplicates(subset=["hash"], keep="first")

#Check class distribution
print("\nClass Distribution:")
print(df["label"].value_counts())

#Resize the images
image_size=(224,224)
for image_path in df["image_path"]:
    with Image.open(image_path) as img:
        img=img.convert("RGB")
        img=img.resize(image_size)
        img.save(image_path)

#Save cleaned dataset
df.to_csv("cleaned_image_dataset.csv", index=False)

print("\nImage dataset cleaning completed!")


