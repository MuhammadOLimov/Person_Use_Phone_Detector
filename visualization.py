import os
import glob
import cv2
from tqdm import tqdm

IMG_DIR = "/home/muhammad/Desktop/select"
LBL_DIR = "/home/muhammad/Desktop/labels"
OUT_DIR = "/home/muhammad/Person_Use_Phone_Detector/visualization_output"

os.makedirs(OUT_DIR, exist_ok=True)

label_files = glob.glob(os.path.join(LBL_DIR, "*.txt"))

print(f"Found {len(label_files)} label files")

# Class nomlari
CLASS_NAMES = {
    0: "employee",
    1: "phone"
}

for lbl_path in tqdm(label_files):
    name = os.path.splitext(os.path.basename(lbl_path))[0]
    img_path = os.path.join(IMG_DIR, name + ".jpg")

    if not os.path.exists(img_path):
        continue

    img = cv2.imread(img_path)
    if img is None:
        continue

    H, W, _ = img.shape

    with open(lbl_path, "r") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split()

        if len(parts) != 5:
            continue

        cls, xc, yc, w, h = map(float, parts)

        cls = int(cls)

        x1 = int((xc - w / 2) * W)
        y1 = int((yc - h / 2) * H)
        x2 = int((xc + w / 2) * W)
        y2 = int((yc + h / 2) * H)

        # Bbox chegaralarini image ichida ushlab qolish
        x1 = max(0, min(W - 1, x1))
        y1 = max(0, min(H - 1, y1))
        x2 = max(0, min(W - 1, x2))
        y2 = max(0, min(H - 1, y2))

        # Class nomi
        label = CLASS_NAMES.get(cls, f"class_{cls}")

        # Rang
        if cls == 1:
            color = (0, 0, 255)      # Phone -> qizil
        else:
            color = (0, 255, 0)      # Person -> yashil

        # Bbox
        cv2.rectangle(
            img,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        # Label o'lchamini aniqlash
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2

        (text_w, text_h), baseline = cv2.getTextSize(
            label,
            font,
            font_scale,
            thickness
        )

        # Label uchun qora fon
        label_y1 = max(0, y1 - text_h - baseline - 5)
        label_y2 = y1

        cv2.rectangle(
            img,
            (x1, label_y1),
            (x1 + text_w + 6, label_y2),
            color,
            -1
        )

        # Label matni
        cv2.putText(
            img,
            label,
            (x1 + 3, y1 - 5),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA
        )

    # Natijani saqlash
    cv2.imwrite(
        os.path.join(OUT_DIR, name + ".jpg"),
        img
    )

print("Visualization completed.")