import marimo as mo
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import pytesseract

folder = Path("img")
files = [
    folder / "palavra1.jpg",
    folder / "palavra2.jpg",
    folder / "palavra3.jpg",
]

# áreas da grade
crop_boxes = {
    "palavra1.jpg": (200, 130, 700, 650),
    "palavra2.jpg": (30, 360, 600, 690),
    "palavra3.jpg": (40, 400, 650, 670),
}

# áreas da lista de palavras (ajuste manual se necessário)
wordlist_boxes = {
    "palavra1.jpg": (250, 100, 470, 600),   # ajustado p/ caber em 481x641
    "palavra2.jpg": (250, 350, 580, 680),   # estimando 600x690 -> reduzido
    "palavra3.jpg": (250, 380, 600, 670),   # idem
}

def preprocess_and_crop(path: Path, crop_box):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Imagem não encontrada: {path}")
    
    x0, y0, x1, y1 = crop_box
    h, w, _ = img.shape
    if x1 > w or y1 > h:
        raise ValueError(f"Crop_box {crop_box} excede dimensões da imagem {path} ({w}x{h})")

    cropped = img[y0:y1, x0:x1]
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    th = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )
    return cropped, th


def preprocess_and_crop(path: Path, crop_box):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Imagem não encontrada: {path}")
    
    h, w, _ = img.shape
    x0, y0, x1, y1 = crop_box

    # Corrigir caso crop_box ultrapasse os limites
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)

    if x0 >= x1 or y0 >= y1:
        raise ValueError(f"Crop inválido {crop_box} para imagem {path} ({w}x{h})")

    cropped = img[y0:y1, x0:x1]
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    th = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )
    return cropped, th


def extract_grid_with_ocr(thresh_img, grid_size=(15, 15)):
    h, w = thresh_img.shape
    rows, cols = grid_size
    cell_h, cell_w = h // rows, w // cols

    matrix = []
    for r in range(rows):
        row = []
        for c in range(cols):
            cell = thresh_img[r*cell_h:(r+1)*cell_h, c*cell_w:(c+1)*cell_w]
            text = pytesseract.image_to_string(
                cell,
                config="--psm 10 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            ).strip()
            row.append(text[0] if len(text) > 0 else " ")
        matrix.append(row)
    return matrix


def extract_wordlist(path: Path, crop_box):
    cropped, th = preprocess_and_crop(path, crop_box)
    text = pytesseract.image_to_string(
        th,
        config="--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    )
    words = [w.strip().upper() for w in text.splitlines() if w.strip()]
    return words


def matrix_to_md(matrix):
    return "\n".join(" ".join(row) for row in matrix)


# função para procurar palavras na matriz
def find_word(matrix, word):
    rows, cols = len(matrix), len(matrix[0])
    directions = [
        (0, 1), (1, 0), (0, -1), (-1, 0),  # horiz/vert
        (1, 1), (-1, -1), (1, -1), (-1, 1) # diagonais
    ]

    for r in range(rows):
        for c in range(cols):
            for dr, dc in directions:
                rr, cc = r, c
                match = True
                for ch in word:
                    if not (0 <= rr < rows and 0 <= cc < cols) or matrix[rr][cc] != ch:
                        match = False
                        break
                    rr += dr
                    cc += dc
                if match:
                    return (r, c), (rr - dr, cc - dc)
    return None


outputs = []
for f in files:
    # OCR da grade
    cropped, th = preprocess_and_crop(f, crop_boxes[f.name])
    matrix = extract_grid_with_ocr(th)

    # OCR da lista de palavras
    words = extract_wordlist(f, wordlist_boxes[f.name])

    # busca palavras
    found = {}
    for w in words:
        pos = find_word(matrix, w)
        found[w] = pos

    # saída marimo
    outputs.append(
        mo.vstack([
            mo.md(f"### {f.name}"),
            mo.hstack([
                mo.image(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB), width=250),
                mo.image(Image.fromarray(th), width=250),
            ]),
            mo.md("#### Grade reconhecida"),
            mo.md(matrix_to_md(matrix)),
            mo.md("#### Palavras encontradas"),
            mo.md("\n".join(f"{w}: {p}" for w, p in found.items()))
        ])
    )

mo.vstack(outputs)
