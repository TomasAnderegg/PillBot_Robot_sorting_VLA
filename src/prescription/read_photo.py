'''
Photo of the prescription (taken with my phone) -> lines of text -> robot tasks.

Phone photos have 2 problems for OCR:
    - the phone does not rotate the pixels, it writes the rotation in the EXIF. So I apply it first,
      and if no drug is found I still try the photo turned by 90, 270 and 180 degrees.
    - they are 4000 px wide: too slow for Tesseract, so I resize them to MAX_SIDE.
    - a photo of a screen has a pixel grid: a small blur + black/white removes it.
    - the dark parts around the paper break the black/white: I crop the page first.

Tesseract on Windows: install it from https://github.com/UB-Mannheim/tesseract/wiki
(tick French and German in "Additional language data"). find_tesseract() looks for it.

If you want to test this file: python read_photo.py my_photo.jpg
'''

import os
import shutil
import sys
from collections import Counter

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageOps

from prescription_parser import prescription_to_tasks

try:                       # iPhone photos are HEIC (Safari usually sends a JPEG, this is just in case)
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

# Where the UB Mannheim installer puts it ("for all users" or "only for me")
TESSERACT_PLACES = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]
OCR_LANGS = ["fra", "eng", "deu"]     # the ones not installed are skipped
MAX_SIDE = 2500       # whole photo
PAGE_SIDE = 2000      # page cropped out of the photo


def find_tesseract():
    '''Path of tesseract.exe, or None. Looks in the PATH first, then in TESSERACT_PLACES.'''
    if shutil.which("tesseract"):
        return shutil.which("tesseract")
    for place in TESSERACT_PLACES:
        if os.path.exists(place):
            return place
    return None


TESSERACT_EXE = find_tesseract()
if TESSERACT_EXE is not None:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_EXE


def open_photo(path):
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)     # apply the rotation written by the phone
    return img.convert("RGB")


def resize_to(gray, side):
    scale = side / max(gray.shape)
    if scale < 1:
        return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def crop_page(gray):
    '''
    Keeps only the paper (the biggest bright area). Without this, the dark parts of the photo
    (table, screen frame) set the black/white threshold and the light grey dosage lines disappear.
    '''
    small = resize_to(gray, 800)
    _, bright = cv2.threshold(cv2.GaussianBlur(small, (9, 9), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))    # fill the holes of the text
    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return gray
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    if w * h < 0.15 * small.shape[0] * small.shape[1]:      # no clear page: keep the whole photo
        return gray
    k = gray.shape[0] / small.shape[0]
    return gray[int(y * k):int((y + h) * k), int(x * k):int((x + w) * k)]


def black_white(gray):
    '''Small blur (removes the pixel grid of a screen) + Otsu threshold.'''
    _, bw = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return bw


def clean_photos(img):
    '''
    4 versions of the photo. No single one works on every photo (paper, screen, shadow, dark room),
    so photo_to_tasks reads all of them and keeps the answer most of them agree on.
    No sharpening: it turned the pixel grid of my screen into "letters".
    '''
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    page = resize_to(crop_page(gray), PAGE_SIDE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(page)    # local contrast
    versions = [
        page,                                   # 1. page, grayscale
        black_white(page),                      # 2. page, black/white
        black_white(clahe),                     # 3. page, local contrast + black/white
        resize_to(gray, MAX_SIDE),              # 4. whole photo, in case the crop cut the page
    ]
    return [Image.fromarray(v) for v in versions]


def photo_to_lines(img):
    if TESSERACT_EXE is None:
        raise RuntimeError("Tesseract not found. Install it from https://github.com/UB-Mannheim/tesseract/wiki "
                           "(tick French + German), then restart phone_app.py")
    installed = pytesseract.get_languages(config="")
    langs = "+".join(l for l in OCR_LANGS if l in installed) or "eng"
    text = pytesseract.image_to_string(img, lang=langs, config="--psm 4")    # psm 4: one column of text
    return [line.strip() for line in text.splitlines() if line.strip()]


def photo_to_tasks(path):
    '''
    Reads the 4 versions of the photo and votes: the task list given by most versions wins.
    If the versions don't agree, the phone shows a warning so I check the table carefully.
    If no version finds a drug, the photo is probably sideways: same thing turned by 90, 270, 180 degrees.
    '''
    versions = clean_photos(open_photo(path))
    first_plan = None
    for angle in [0, 90, 270, 180]:
        plans = []
        for img in versions:
            if angle != 0:
                img = img.rotate(angle, expand=True)
            plans.append(prescription_to_tasks(photo_to_lines(img)))
        if first_plan is None:
            first_plan = plans[0]

        ok_plans = [p for p in plans if p["ok"]]
        if len(ok_plans) > 0:
            votes = Counter(tuple(t["task"] for t in p["tasks"]) for p in ok_plans)
            best, n_votes = votes.most_common(1)[0]          # ties: the first version wins
            plan = [p for p in ok_plans if tuple(t["task"] for t in p["tasks"]) == best][0]
            if len(votes) > 1 or n_votes < len(plans):
                plan["warnings"].insert(0, f"only {n_votes}/{len(plans)} readings of the photo agree: "
                                           "check the table carefully")
        else:
            with_pills = [p for p in plans if len(p["items"]) > 0]
            if len(with_pills) == 0:
                continue                                       # nothing found: try the photo turned
            plan = max(with_pills, key=lambda p: len(p["items"]))
        if angle != 0:
            plan["warnings"].append(f"photo read after turning it by {angle} degrees")
        return plan
    return first_plan


def main():
    plan = photo_to_tasks(sys.argv[1])
    print("OCR:")
    for line in plan["ocr_lines"]:
        print("   ", line)
    print("\nok:", plan["ok"])
    for e in plan["errors"]:
        print("ERROR:", e)
    for w in plan["warnings"]:
        print("warning:", w)
    for i, t in enumerate(plan["tasks"]):
        print(f"{i + 1}. {t['task']}")


if __name__ == "__main__":

    main()
