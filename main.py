from fastapi import FastAPI, UploadFile, File, Query
from fastapi.responses import Response, JSONResponse
from io import BytesIO
import cv2
import importlib.metadata as importlib_metadata
import numpy as np
import logging
import os
import re
import time
import unicodedata
from PIL import Image, ImageOps


_original_distribution_version = importlib_metadata.version


def patched_distribution_version(distribution_name: str):
    """
    PaddleX checks for the opencv-contrib-python package name, but this service
    runs correctly with opencv-python-headless because it only needs cv2.
    """
    if distribution_name == "opencv-contrib-python":
        try:
            return _original_distribution_version(distribution_name)
        except importlib_metadata.PackageNotFoundError:
            for alternative in (
                "opencv-python-headless",
                "opencv-python",
                "opencv-contrib-python-headless",
            ):
                try:
                    return _original_distribution_version(alternative)
                except importlib_metadata.PackageNotFoundError:
                    continue

    return _original_distribution_version(distribution_name)


importlib_metadata.version = patched_distribution_version

try:
    from paddleocr import PaddleOCR
except Exception:
    PaddleOCR = None

try:
    import easyocr
except Exception:
    easyocr = None

app = FastAPI(title="OpenCV Preprocess Service")

logger = logging.getLogger("opencv-service")
_paddle_reader = None
_easyocr_reader = None

DETECT_LONG_SIDE = 1400
OCR_TARGET_WIDTH = int(os.getenv("OCR_TARGET_WIDTH", "1500"))
OCR_MAX_WIDTH = int(os.getenv("OCR_MAX_WIDTH", "1600"))
MIN_TEXT_CONF = 0.15
MRZ_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"
OCR_ENGINE = os.getenv("OCR_ENGINE", "paddle").lower()
PADDLE_DEVICE = os.getenv("PADDLE_DEVICE", "cpu")


def get_paddle_reader():
    global _paddle_reader

    if OCR_ENGINE == "easyocr" or PaddleOCR is None:
        return None
    if _paddle_reader is not None:
        return _paddle_reader

    base_kwargs = {
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": False,
        "device": PADDLE_DEVICE,
        "enable_mkldnn": os.getenv("PADDLE_ENABLE_MKLDNN", "0") == "1",
        "cpu_threads": int(os.getenv("PADDLE_CPU_THREADS", "4")),
    }

    model_kwargs = {}
    if os.getenv("PADDLE_USE_MOBILE_MODELS", "1") != "0":
        model_kwargs = {
            "text_detection_model_name": os.getenv("PADDLE_DET_MODEL", "PP-OCRv5_mobile_det"),
            "text_recognition_model_name": os.getenv("PADDLE_REC_MODEL", "latin_PP-OCRv5_mobile_rec"),
            "text_recognition_batch_size": int(os.getenv("PADDLE_REC_BATCH_SIZE", "6")),
        }

    attempts = [
        {**base_kwargs, **model_kwargs},
        base_kwargs,
        {
            "use_angle_cls": False,
            "lang": os.getenv("PADDLE_LANG", "es"),
            "show_log": False,
            "use_gpu": PADDLE_DEVICE.startswith("gpu"),
        },
    ]

    for kwargs in attempts:
        try:
            _paddle_reader = PaddleOCR(**kwargs)
            logger.info("PaddleOCR initialized", extra={"kwargs": kwargs})
            return _paddle_reader
        except TypeError:
            continue
        except Exception as exc:
            logger.warning("PaddleOCR init failed: %s", exc)
            continue

    return None


def get_easyocr_reader():
    global _easyocr_reader

    if easyocr is None:
        return None
    if _easyocr_reader is None:
        _easyocr_reader = easyocr.Reader(["es"], gpu=PADDLE_DEVICE.startswith("gpu"))
    return _easyocr_reader


def decode_upload_image(data: bytes) -> np.ndarray | None:
    """
    OpenCV ignores EXIF orientation in many phone photos. Pillow applies it first,
    which avoids running OCR over a sideways document.
    """
    try:
        pil_img = Image.open(BytesIO(data))
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        rgb = np.array(pil_img)
        if rgb.size == 0:
            return None
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        img_array = np.frombuffer(data, np.uint8)
        return cv2.imdecode(img_array, cv2.IMREAD_COLOR)


def resize_long_side(img: np.ndarray, long_side: int = DETECT_LONG_SIDE) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    current = max(h, w)
    if current <= 0 or current <= long_side:
        return img.copy(), 1.0

    scale = long_side / float(current)
    resized = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return resized, scale


def resize_to_width(img: np.ndarray, target_width: int | None = None, max_width: int | None = None) -> np.ndarray:
    target_width = OCR_TARGET_WIDTH if target_width is None else target_width
    max_width = OCR_MAX_WIDTH if max_width is None else max_width
    h, w = img.shape[:2]
    if w <= 0:
        return img.copy()

    desired_width = w
    if w < target_width:
        desired_width = target_width
    elif w > max_width:
        desired_width = max_width

    if desired_width == w:
        return img.copy()

    scale = desired_width / float(w)
    interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    return cv2.resize(img, (desired_width, max(1, int(h * scale))), interpolation=interpolation)


def clahe_gray(gray: np.ndarray) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(gray)


def sharpen(img: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (0, 0), 1.15)
    return cv2.addWeighted(img, 1.55, blur, -0.55, 0)


def enhance_color(img_bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_chan = clahe_gray(l_chan)
    enhanced = cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    return sharpen(enhanced)


def make_ocr_variants(img_bgr: np.ndarray) -> list[tuple[str, np.ndarray]]:
    base = resize_to_width(img_bgr)
    color = enhance_color(base)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    gray = clahe_gray(gray)
    gray = sharpen(gray)
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        35,
        11,
    )
    return [
        ("color", color),
        ("gray", gray),
        ("adaptive", binary),
    ]


def make_mrz_variants(roi_bgr: np.ndarray) -> list[tuple[str, np.ndarray]]:
    roi = resize_to_width(roi_bgr, target_width=1500, max_width=1900)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = clahe_gray(gray)
    gray = sharpen(gray)
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        9,
    )
    return [
        ("mrz_gray", gray),
        ("mrz_binary", binary),
    ]


def blur_score_laplacian(gray: np.ndarray) -> float:
    """
    Mide nitidez con Varianza del Laplaciano.
    Más alto = más nítido. Más bajo = más borroso.
    """
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def order_points(pts: np.ndarray) -> np.ndarray:
    pts = pts.astype(np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)

    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]

    return np.array([tl, tr, br, bl], dtype=np.float32)


def four_point_transform(image: np.ndarray, pts: np.ndarray) -> np.ndarray:
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = int(max(widthA, widthB))

    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = int(max(heightA, heightB))

    maxWidth = max(maxWidth, 1)
    maxHeight = max(maxHeight, 1)

    dst = np.array(
        [[0, 0], [maxWidth - 1, 0], [maxWidth - 1, maxHeight - 1], [0, maxHeight - 1]],
        dtype=np.float32,
    )

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    return warped


def contour_to_quad(contour: np.ndarray) -> np.ndarray | None:
    peri = cv2.arcLength(contour, True)
    if peri <= 0:
        return None

    for epsilon in (0.015, 0.02, 0.03, 0.045, 0.06):
        approx = cv2.approxPolyDP(contour, epsilon * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)

    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect)
    return box.astype(np.float32)


def score_quad(quad: np.ndarray, image_shape: tuple[int, int]) -> tuple[float, dict] | None:
    h, w = image_shape
    image_area = float(max(h * w, 1))
    rect = order_points(quad)
    (tl, tr, br, bl) = rect

    width = max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))
    height = max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))
    if width < 80 or height < 80:
        return None

    aspect = max(width, height) / max(min(width, height), 1.0)
    if aspect < 1.10 or aspect > 2.60:
        return None

    area = abs(cv2.contourArea(rect))
    area_ratio = area / image_area
    if area_ratio < 0.08 or area_ratio > 0.98:
        return None

    ratio_score = max(0.0, 1.0 - abs(aspect - 1.58) / 1.20)
    area_score = min(area_ratio / 0.65, 1.0)
    score = area_score * 0.65 + ratio_score * 0.35

    return score, {
        "area_ratio": float(area_ratio),
        "aspect_ratio": float(aspect),
    }


def build_document_masks(gray: np.ndarray) -> list[np.ndarray]:
    gray = cv2.bilateralFilter(gray, 7, 65, 65)
    gray = clahe_gray(gray)
    median = float(np.median(gray))
    lower = int(max(0, 0.66 * median))
    upper = int(min(255, max(80, 1.33 * median)))

    edges_auto = cv2.Canny(gray, lower, upper)
    edges_soft = cv2.Canny(gray, 35, 130)
    gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    gradient = cv2.threshold(gradient, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    masks = []
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    for mask in (edges_auto, edges_soft, gradient):
        mask = cv2.dilate(mask, None, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=2)
        masks.append(mask)
    return masks


def detect_document_quad(img_bgr: np.ndarray):
    """
    Finds the ID-card quadrilateral. It combines edge and morphology masks, then
    keeps the card-like contour with the strongest area/aspect score.
    """
    resized, scale = resize_long_side(img_bgr, DETECT_LONG_SIDE)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    masks = build_document_masks(gray)

    best_quad = None
    best_score = -1.0
    best_meta = {}

    for mask in masks:
        cnts, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:24]

        for contour in cnts:
            quad = contour_to_quad(contour)
            if quad is None:
                continue

            scored = score_quad(quad, resized.shape[:2])
            if scored is None:
                continue

            score, meta = scored
            if score > best_score:
                best_score = score
                best_quad = quad
                best_meta = meta

    if best_quad is None:
        return False, None, {}

    return True, best_quad / scale, best_meta


def normalize_document_orientation(doc_bgr: np.ndarray) -> np.ndarray:
    h, w = doc_bgr.shape[:2]
    if h > w * 1.18:
        return cv2.rotate(doc_bgr, cv2.ROTATE_90_CLOCKWISE)
    return doc_bgr


def preprocess_document(img_bgr: np.ndarray):
    """
    1) Detect card and correct perspective.
    2) Normalize orientation/size.
    3) Measure blur on the normalized document.
    """
    found, quad, doc_meta = detect_document_quad(img_bgr)

    if found and quad is not None:
        doc = four_point_transform(img_bgr, quad)
        doc_detected = True
    else:
        doc = img_bgr.copy()
        doc_detected = False

    if doc_detected:
        doc = normalize_document_orientation(doc)
    doc = resize_to_width(doc)

    gray = cv2.cvtColor(doc, cv2.COLOR_BGR2GRAY)
    score = blur_score_laplacian(gray)

    meta = {
        "doc_detected": doc_detected,
        "blur_score": score,
        "doc_area_ratio": doc_meta.get("area_ratio"),
        "doc_aspect_ratio": doc_meta.get("aspect_ratio"),
        "processed_width": int(doc.shape[1]),
        "processed_height": int(doc.shape[0]),
    }
    return doc, meta


def normalize_ocr_text(text: str) -> str:
    text = str(text or "").replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def bbox_rect(bbox) -> tuple[float, float, float, float]:
    arr = np.asarray(bbox, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2:
        return 0.0, 0.0, 0.0, 0.0
    x1, y1 = arr.min(axis=0)
    x2, y2 = arr.max(axis=0)
    return float(x1), float(y1), float(x2), float(y2)


def rect_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def obj_get(obj, key: str, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    if hasattr(obj, key):
        return getattr(obj, key)
    try:
        return obj[key]
    except Exception:
        return default


def rect_to_poly(box) -> list[list[int]]:
    values = np.asarray(box).astype(float).reshape(-1).tolist()
    if len(values) >= 4:
        x1, y1, x2, y2 = values[:4]
        return [[int(x1), int(y1)], [int(x2), int(y1)], [int(x2), int(y2)], [int(x1), int(y2)]]
    return [[0, 0], [0, 0], [0, 0], [0, 0]]


def normalize_paddle_input(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def parse_paddle_page(page) -> list[tuple[list, str, float]]:
    items = []

    texts = obj_get(page, "rec_texts")
    scores = obj_get(page, "rec_scores")
    polys = obj_get(page, "rec_polys")
    boxes = obj_get(page, "rec_boxes")

    if texts is not None and scores is not None:
        for index, text in enumerate(list(texts)):
            conf = float(list(scores)[index]) if index < len(scores) else 0.0
            if polys is not None and index < len(polys):
                bbox = polys[index]
                if hasattr(bbox, "tolist"):
                    bbox = bbox.tolist()
            elif boxes is not None and index < len(boxes):
                bbox = rect_to_poly(boxes[index])
            else:
                bbox = [[0, 0], [0, 0], [0, 0], [0, 0]]
            items.append((bbox, str(text), conf))
        return items

    if isinstance(page, dict):
        res = page.get("res")
        if res is not None:
            return parse_paddle_page(res)

    return items


def parse_old_paddle_result(result) -> list[tuple[list, str, float]]:
    items = []
    if not isinstance(result, list):
        return items

    pages = result
    if pages and isinstance(pages[0], list) and pages[0] and isinstance(pages[0][0], (int, float)):
        pages = [result]

    for page in pages:
        if not isinstance(page, list):
            continue
        for row in page:
            try:
                bbox = row[0]
                text, conf = row[1]
                items.append((bbox, str(text), float(conf or 0.0)))
            except Exception:
                continue
    return items


def paddle_readtext(image: np.ndarray) -> list[tuple[list, str, float]]:
    paddle_reader = get_paddle_reader()
    if paddle_reader is None:
        return []

    image = normalize_paddle_input(image)

    try:
        if hasattr(paddle_reader, "predict"):
            result = paddle_reader.predict(image)
            items = []
            for page in result:
                items.extend(parse_paddle_page(page))
            if items:
                return items
        if hasattr(paddle_reader, "ocr"):
            result = paddle_reader.ocr(image, cls=False)
            return parse_old_paddle_result(result)
    except Exception as exc:
        logger.warning("PaddleOCR read failed: %s", exc)

    return []


def easyocr_readtext(
    image: np.ndarray,
    *,
    allowlist: str | None,
    rotation: bool,
    decoder: str,
    mag_ratio: float,
    text_threshold: float,
    low_text: float,
):
    reader = get_easyocr_reader()
    if reader is None:
        return []

    kwargs = {
        "detail": 1,
        "paragraph": False,
        "decoder": decoder,
        "beamWidth": 5,
        "batch_size": 6,
        "workers": 0,
        "text_threshold": text_threshold,
        "low_text": low_text,
        "link_threshold": 0.30,
        "canvas_size": 2560,
        "mag_ratio": mag_ratio,
        "slope_ths": 0.18,
        "ycenter_ths": 0.55,
        "height_ths": 0.65,
        "width_ths": 0.85,
        "add_margin": 0.05,
    }
    if allowlist:
        kwargs["allowlist"] = allowlist
    if rotation:
        kwargs["rotation_info"] = [90, 270]

    try:
        return reader.readtext(image, **kwargs)
    except Exception as exc:
        logger.warning("EasyOCR read failed: %s", exc)
        return []


def safe_readtext(
    image: np.ndarray,
    *,
    allowlist: str | None = None,
    rotation: bool = False,
    decoder: str = "greedy",
    mag_ratio: float = 1.25,
    text_threshold: float = 0.45,
    low_text: float = 0.25,
):
    results = []
    if OCR_ENGINE != "easyocr":
        results = paddle_readtext(image)

    if results or OCR_ENGINE == "paddle_only":
        return results

    return easyocr_readtext(
        image,
        allowlist=allowlist,
        rotation=rotation,
        decoder=decoder,
        mag_ratio=mag_ratio,
        text_threshold=text_threshold,
        low_text=low_text,
    )


def dedupe_ocr_items(raw_items: list[dict]) -> list[dict]:
    merged: list[dict] = []

    for item in raw_items:
        text = normalize_ocr_text(item.get("text", ""))
        conf = float(item.get("conf", 0.0) or 0.0)
        if not text:
            continue
        if conf < MIN_TEXT_CONF and len(text) <= 2:
            continue

        key = re.sub(r"\s+", "", text).upper()
        rect = item.get("_rect") or bbox_rect(item.get("bbox", []))
        match = None

        for existing in merged:
            same_text = existing["_key"] == key
            overlaps = rect_iou(existing["_rect"], rect) >= 0.28
            if same_text and overlaps:
                match = existing
                break

        if match is None:
            item["text"] = text
            item["conf"] = conf
            item["_key"] = key
            item["_rect"] = rect
            merged.append(item)
            continue

        if conf > match["conf"]:
            match.update({
                "text": text,
                "conf": conf,
                "bbox": item.get("bbox", match.get("bbox")),
                "source": item.get("source", match.get("source")),
                "_rect": rect,
            })

    heights = [max(1.0, item["_rect"][3] - item["_rect"][1]) for item in merged]
    line_height = float(np.median(heights)) if heights else 24.0

    def sort_key(item: dict):
        x1, y1, _x2, y2 = item["_rect"]
        cy = (y1 + y2) / 2.0
        return (round(cy / max(line_height * 0.85, 1.0)), cy, x1)

    merged.sort(key=sort_key)
    for item in merged:
        item.pop("_key", None)
        item.pop("_rect", None)
    return merged


def run_ocr_items(doc_bgr: np.ndarray) -> list[dict]:
    raw_items: list[dict] = []
    variants = make_ocr_variants(doc_bgr)

    def read_variant(variant_name: str, image: np.ndarray, *, rotation: bool = False):
        results = safe_readtext(image, rotation=rotation)
        for bbox, text, conf in results:
            raw_items.append({
                "text": str(text),
                "conf": float(conf or 0.0),
                "bbox": bbox_to_json(bbox),
                "_rect": bbox_rect(bbox),
                "source": variant_name,
            })

    read_variant(variants[0][0], variants[0][1])

    items = dedupe_ocr_items(raw_items)
    if len(items) < 8 or average_confidence(items) < 0.45:
        read_variant(variants[1][0], variants[1][1])
        items = dedupe_ocr_items(raw_items)

    if len(items) < 5 or average_confidence(items) < 0.35:
        read_variant(variants[2][0], variants[2][1])
        items = dedupe_ocr_items(raw_items)

    if len(items) < 3:
        read_variant("gray_rotated", variants[1][1], rotation=True)
        items = dedupe_ocr_items(raw_items)

    return items


def normalize_mrz_text(text: str) -> str:
    t = str(text or "").upper()
    replacements = {
        " ": "",
        "\n": "",
        "\t": "",
        "«": "<",
        "‹": "<",
        "›": "<",
        ">": "<",
        "{": "<",
        "}": "<",
        "[": "<",
        "]": "<",
        "(": "<",
        ")": "<",
        "-": "<",
        "_": "<",
        ".": "",
        ",": "",
        ":": "",
        ";": "",
        "'": "",
        '"': "",
    }
    for old, new in replacements.items():
        t = t.replace(old, new)
    t = re.sub(r"[^A-Z0-9<]", "", t)
    t = re.sub(r"^[I1L]?B[0O]L", "I<BOL", t)
    t = re.sub(r"^[1IL]<B[0O]L", "I<BOL", t)
    t = t.replace("I<B0L", "I<BOL").replace("1<BOL", "I<BOL").replace("L<BOL", "I<BOL")
    return t


def normalize_digits(value: str) -> str:
    trans = str.maketrans({
        "O": "0",
        "Q": "0",
        "D": "0",
        "I": "1",
        "L": "1",
        "Z": "2",
        "S": "5",
        "B": "8",
        "G": "6",
    })
    return re.sub(r"\D", "", value.translate(trans))


def extract_mrz_document_number(line: str) -> str | None:
    line = normalize_mrz_text(line)
    match = re.search(r"I<BOL([A-Z0-9]{5,12})", line)
    if not match:
        return None

    digits = normalize_digits(match.group(1))
    if len(digits) < 5:
        return None
    if len(digits) >= 8:
        return digits[:8]
    return digits


def fix_mrz_line(line: str) -> str:
    line = normalize_mrz_text(line)
    doc_number = extract_mrz_document_number(line)
    if doc_number:
        line = re.sub(r"I<BOL[A-Z0-9]{5,12}", f"I<BOL{doc_number}", line, count=1)
    return line


def is_valid_mrz_document_line(line: str) -> bool:
    line = fix_mrz_line(line)
    return (
        "I<BOL" in line
        and len(line) >= 20
        and line.count("<") >= 4
        and extract_mrz_document_number(line) is not None
    )


def group_mrz_fragments(results) -> list[dict]:
    fragments = []
    for bbox, text, conf in results:
        t = normalize_mrz_text(text)
        if len(t) < 3:
            continue
        if "<" not in t and not re.search(r"[A-Z0-9]{8,}", t):
            continue

        x1, y1, x2, y2 = bbox_rect(bbox)
        fragments.append({
            "text": t,
            "conf": float(conf or 0.0),
            "rect": (x1, y1, x2, y2),
            "cy": (y1 + y2) / 2.0,
            "height": max(1.0, y2 - y1),
        })

    if not fragments:
        return []

    fragments.sort(key=lambda f: f["cy"])
    median_h = float(np.median([f["height"] for f in fragments]))
    max_gap = max(12.0, median_h * 0.75)
    groups: list[list[dict]] = []

    for fragment in fragments:
        if not groups or abs(fragment["cy"] - np.mean([f["cy"] for f in groups[-1]])) > max_gap:
            groups.append([fragment])
        else:
            groups[-1].append(fragment)

    lines = []
    for group in groups:
        group.sort(key=lambda f: f["rect"][0])
        text = fix_mrz_line("".join(f["text"] for f in group))
        if len(text) < 8:
            continue

        conf = float(np.mean([f["conf"] for f in group]))
        x1 = min(f["rect"][0] for f in group)
        y1 = min(f["rect"][1] for f in group)
        x2 = max(f["rect"][2] for f in group)
        y2 = max(f["rect"][3] for f in group)
        score = conf + min(len(text), 44) / 120.0 + min(text.count("<"), 16) / 80.0
        if "I<BOL" in text:
            score += 0.45
        lines.append({
            "text": text,
            "conf": conf,
            "score": score,
            "bbox": [[int(x1), int(y1)], [int(x2), int(y1)], [int(x2), int(y2)], [int(x1), int(y2)]],
        })

    return lines


def dedupe_mrz_candidates(candidates: list[dict]) -> list[dict]:
    by_text: dict[str, dict] = {}
    for candidate in candidates:
        text = fix_mrz_line(candidate.get("text", ""))
        if not text:
            continue
        candidate["text"] = text
        current = by_text.get(text)
        if current is None or candidate.get("score", 0.0) > current.get("score", 0.0):
            by_text[text] = candidate
    return list(by_text.values())


def select_mrz_lines(candidates: list[dict]) -> list[dict]:
    candidates = dedupe_mrz_candidates(candidates)
    candidates.sort(key=lambda c: c.get("score", 0.0), reverse=True)

    selected: list[dict] = []

    def add_first(predicate):
        for candidate in candidates:
            if candidate in selected:
                continue
            if predicate(candidate["text"]):
                selected.append(candidate)
                return

    add_first(lambda t: "I<BOL" in t or extract_mrz_document_number(t) is not None)
    add_first(lambda t: re.search(r"\d{6}[0-9<]?[MF]\d{6,}", t) is not None)
    add_first(lambda t: "<<" in t and "I<BOL" not in t)

    for candidate in candidates:
        if len(selected) >= 3:
            break
        if candidate not in selected:
            selected.append(candidate)

    return selected[:3]


def build_mrz_info(candidates: list[dict]) -> dict:
    selected = select_mrz_lines(candidates)
    lines = [line["text"] for line in selected]
    doc_numbers = [
        extract_mrz_document_number(line)
        for line in lines
        if is_valid_mrz_document_line(line)
    ]
    doc_number = next((num for num in doc_numbers if num), None)
    has_document_line = any(is_valid_mrz_document_line(line) for line in lines)
    has_line_shape = any(line.count("<") >= 4 and len(line) >= 15 for line in lines)
    mrz_found = bool(has_document_line and has_line_shape)
    mrz_conf = max([float(line.get("conf", 0.0)) for line in selected], default=0.0)
    mrz_text = "\n".join(lines) if lines else None

    return {
        "mrz_found": mrz_found,
        "mrz_conf": mrz_conf,
        "mrz_sample": " ".join(lines)[:180] if lines else None,
        "mrz_lines": lines,
        "mrz_text": mrz_text,
        "mrz_document_number": doc_number,
    }


def detect_mrz_from_items(items: list[dict]) -> dict:
    candidates: list[dict] = []

    for item in items:
        text = fix_mrz_line(item.get("text", ""))
        if len(text) < 8:
            continue
        if "<" not in text and "I<BOL" not in text:
            continue

        conf = float(item.get("conf", 0.0) or 0.0)
        score = conf + min(len(text), 44) / 120.0 + min(text.count("<"), 16) / 80.0
        if "I<BOL" in text:
            score += 0.45

        candidates.append({
            "text": text,
            "conf": conf,
            "score": score,
            "bbox": item.get("bbox", []),
            "source": item.get("source", "ocr_items"),
        })

    return build_mrz_info(candidates)


def detect_mrz(doc_bgr: np.ndarray):
    """
    Detects and reconstructs MRZ lines from the lower part of the back side.
    EasyOCR often splits MRZ into fragments, so this rebuilds lines by y/x
    coordinates and normalizes common OCR confusions.
    """
    h, w = doc_bgr.shape[:2]
    if h < 50 or w < 50:
        return {
            "mrz_found": False,
            "mrz_conf": 0.0,
            "mrz_sample": None,
            "mrz_lines": [],
            "mrz_text": None,
            "mrz_document_number": None,
        }

    exhaustive_mrz = os.getenv("OCR_EXHAUSTIVE_MRZ", "0") == "1"
    start_ratios = (0.55, 0.45) if exhaustive_mrz else (0.55,)

    candidates: list[dict] = []
    for start_ratio in start_ratios:
        y0 = int(h * start_ratio)
        roi = doc_bgr[y0:h, 0:w]
        variants = make_mrz_variants(roi)
        if not exhaustive_mrz:
            variants = variants[:1]

        for variant_name, image in variants:
            results = safe_readtext(
                image,
                allowlist=MRZ_ALLOWLIST,
                rotation=False,
                decoder="beamsearch",
                mag_ratio=1.45,
                text_threshold=0.35,
                low_text=0.20,
            )
            candidates.extend(group_mrz_fragments(results))

            for bbox, text, conf in results:
                t = fix_mrz_line(text)
                if len(t) < 8:
                    continue
                if "<" not in t and "I<BOL" not in t:
                    continue

                score = float(conf or 0.0) + min(len(t), 44) / 120.0 + min(t.count("<"), 16) / 80.0
                if "I<BOL" in t:
                    score += 0.45
                candidates.append({
                    "text": t,
                    "conf": float(conf or 0.0),
                    "score": score,
                    "bbox": bbox_to_json(bbox),
                    "source": variant_name,
                })

            info = build_mrz_info(candidates)
            if info["mrz_found"]:
                return info

    return build_mrz_info(candidates)


def empty_mrz_info() -> dict:
    return {
        "mrz_found": False,
        "mrz_conf": 0.0,
        "mrz_sample": None,
        "mrz_lines": [],
        "mrz_text": None,
        "mrz_document_number": None,
    }


def append_mrz_items(items: list[dict], mrz_info: dict, image_shape: tuple[int, int, int]) -> list[dict]:
    lines = mrz_info.get("mrz_lines") or []
    if not lines:
        return items

    existing = {normalize_mrz_text(item.get("text", "")) for item in items}
    h, w = image_shape[:2]
    y = int(h * 0.72)
    conf = float(mrz_info.get("mrz_conf") or 0.0)

    for index, line in enumerate(lines):
        normalized = normalize_mrz_text(line)
        if not normalized or normalized in existing:
            continue

        line_y = min(h - 2, y + index * 34)
        items.append({
            "text": normalized,
            "conf": conf,
            "bbox": [[0, line_y], [w, line_y], [w, min(h, line_y + 28)], [0, min(h, line_y + 28)]],
            "source": "mrz_reconstructed",
        })
        existing.add(normalized)

    return items


def average_confidence(items: list[dict]) -> float:
    confs = [float(item.get("conf") or 0.0) for item in items if item.get("text")]
    if not confs:
        return 0.0
    top = sorted(confs, reverse=True)[: min(20, len(confs))]
    return float(np.mean(top))


def text_from_items(items: list[dict]) -> str:
    return "\n".join(item["text"] for item in items if normalize_ocr_text(item.get("text", "")))


def quality_warnings(meta: dict, blurry: bool, items: list[dict]) -> list[str]:
    warnings = []
    ocr_conf = average_confidence(items)

    if not meta.get("doc_detected"):
        warnings.append("document_contour_not_detected")
    if blurry:
        warnings.append("image_blurry")
    if len(items) < 6:
        warnings.append("few_text_blocks")
    if ocr_conf < 0.35:
        warnings.append("low_ocr_confidence")

    return warnings


def quality_score(meta: dict, blurry: bool, items: list[dict]) -> float:
    blur_score = float(meta.get("blur_score") or 0.0)
    blur_component = min(1.0, blur_score / 260.0)
    conf_component = average_confidence(items)
    text_component = min(1.0, len(items) / 14.0)
    penalty = 0.12 if blurry else 0.0
    if not meta.get("doc_detected"):
        penalty += 0.10
    return float(max(0.0, min(1.0, 0.40 * blur_component + 0.40 * conf_component + 0.20 * text_component - penalty)))


def should_attempt_ocr(meta: dict) -> bool:
    if meta.get("doc_detected"):
        return True
    return float(meta.get("blur_score") or 0.0) >= 15.0


def detect_ci_type(detect_type: bool, meta: dict, mrz_info: dict) -> str:
    if not detect_type:
        return "UNKNOWN"
    if mrz_info.get("mrz_found"):
        return "TypeB"
    if meta.get("doc_detected"):
        return "TypeA"
    return "UNKNOWN"


def strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", str(text or ""))
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def normalize_for_validation(text: str) -> str:
    text = strip_accents(text).upper()
    text = re.sub(r"[^A-Z0-9<]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def validation_text(items: list[dict], mrz_info: dict) -> str:
    parts = [item.get("text", "") for item in items]
    parts.extend(mrz_info.get("mrz_lines") or [])
    if mrz_info.get("mrz_sample"):
        parts.append(mrz_info["mrz_sample"])
    return normalize_for_validation(" ".join(parts))


def has_any(text: str, needles: tuple[str, ...]) -> bool:
    return any(needle in text for needle in needles)


def add_evidence(evidence: list[str], name: str, present: bool) -> int:
    if present:
        evidence.append(name)
        return 1
    return 0


def should_run_mrz_fallback(classification: dict) -> bool:
    if classification.get("side") == "front":
        return False
    if classification.get("side") == "back" and classification.get("version") == "TypeA":
        return False
    if classification.get("side") == "back" and classification.get("version") == "TypeB":
        return False

    scores = classification.get("scores") or {}
    return int(scores.get("TypeB_back") or 0) >= 2


def detect_qr_code(img_bgr: np.ndarray) -> bool:
    try:
        detector = cv2.QRCodeDetector()
        _decoded, points, _straight = detector.detectAndDecode(img_bgr)
        if points is not None:
            return True
        retval, _decoded_info, points_multi, _straight_multi = detector.detectAndDecodeMulti(img_bgr)
        return bool(retval or points_multi is not None)
    except Exception:
        return False


def classify_ci_image(items: list[dict], mrz_info: dict, qr_found: bool) -> dict:
    text = validation_text(items, mrz_info)
    evidence: list[str] = []

    new_back_lugar = has_any(text, ("LUGAR DE NACIMIENTO", "LUGAR NACIMIENTO"))
    new_back_domicilio = "DOMICILIO" in text
    new_back_ocupacion = has_any(text, ("OCUPACION", "OCUPACI", "PROFESION"))
    new_back_estado_civil = "ESTADO CIVIL" in text
    new_back_pulgar = has_any(text, ("PULGAR", "PULGAR DER"))
    new_back_mrz_fragment = has_any(text, ("I<BOL", "IBOL", "<<<<"))

    typeb_back = 0
    typeb_back += 3 if mrz_info.get("mrz_found") else 0
    typeb_back += 2 if mrz_info.get("mrz_document_number") else 0
    typeb_back += add_evidence(evidence, "lugar_nacimiento", new_back_lugar)
    typeb_back += add_evidence(evidence, "domicilio", new_back_domicilio)
    typeb_back += add_evidence(evidence, "ocupacion", new_back_ocupacion)
    typeb_back += add_evidence(evidence, "estado_civil", new_back_estado_civil)
    typeb_back += add_evidence(evidence, "pulgar", new_back_pulgar)
    typeb_back += add_evidence(evidence, "mrz_fragment", new_back_mrz_fragment)
    typeb_back += add_evidence(evidence, "back_qr", bool(qr_found and (new_back_lugar or new_back_domicilio)))
    typeb_back += add_evidence(evidence, "mrz", bool(mrz_info.get("mrz_found")))

    typeb_front = 0
    typeb_front += add_evidence(evidence, "estado_plurinacional", "ESTADO PLURINACIONAL" in text)
    typeb_front += add_evidence(evidence, "cedula_identidad", has_any(text, ("CEDULA DE IDENTIDAD", "IDENTIDAD")))
    typeb_front += add_evidence(evidence, "segip", has_any(text, ("SERVICIO GENERAL", "IDENTIFICACION PERSONAL")))
    typeb_front += add_evidence(evidence, "serie", "SERIE" in text)
    typeb_front += add_evidence(evidence, "seccion", has_any(text, ("SECCION", "SECC", "SECCIO")))
    typeb_front += add_evidence(evidence, "nombres", has_any(text, ("NOMBRES", "NOMBRE", "CONREES")))
    typeb_front += add_evidence(evidence, "apellidos", "APELLIDOS" in text)
    typeb_front += add_evidence(evidence, "fecha_nacimiento", "NACIMIENTO" in text)
    typeb_front += add_evidence(evidence, "fecha_emision", has_any(text, ("EMISION", "EMISI", "FECFIA DE EMISION")))
    typeb_front += add_evidence(evidence, "fecha_expiracion", has_any(text, ("FECHA DE EXPIRACION", "FECFIA DE EXPIRACION", "EXPIRACION")))
    typeb_front += add_evidence(evidence, "firma_titular", has_any(text, ("FIRMA DEL TITULAR", "TITULAR")))

    typea_front = 0
    typea_front += add_evidence(evidence, "old_serie", "SERIE" in text)
    typea_front += add_evidence(evidence, "old_seccion", has_any(text, ("SECCION", "SECC")))
    typea_front += add_evidence(evidence, "old_emitida", has_any(text, ("EMITIDA", "EMIT", "EMID")))
    typea_front += add_evidence(evidence, "old_expira", has_any(text, ("EXPIRA", "EXPI")))
    typea_front += add_evidence(evidence, "old_firma", has_any(text, ("FIRMA", "FIRMADEL")))
    typea_front += add_evidence(evidence, "old_ci_number_label", has_any(text, (" NO ", " NRO ", "NRO", "NO ")))
    typea_front += 1 if qr_found else 0
    if qr_found:
        evidence.append("qr")

    old_back_core = has_any(text, ("CERTIFICA", "CERTIF", "PERTENECE", "NACIDO EL", "NACIDO", "NACID", "DOCUMENTOS REGISTRADOS", "REGISTRADOS"))
    typea_back = 0
    typea_back += add_evidence(evidence, "certifica", has_any(text, ("CERTIFICA", "CERTIF", "PERTENECE")))
    typea_back += add_evidence(evidence, "old_nacido", has_any(text, ("NACIDO EL", "NACIDO", "NACID")))
    typea_back += add_evidence(evidence, "old_estado_civil", old_back_core and "ESTADO CIVIL" in text)
    typea_back += add_evidence(evidence, "old_ocupacion", old_back_core and has_any(text, ("PROFESION", "OCUPACION", "OCUPACI")))
    typea_back += add_evidence(evidence, "old_domicilio", old_back_core and "DOMICILIO" in text)
    typea_back += add_evidence(evidence, "documentos_registrados", has_any(text, ("DOCUMENTOS REGISTRADOS", "REGISTRADOS")))

    scores = {
        "TypeB_back": typeb_back,
        "TypeB_front": typeb_front,
        "TypeA_front": typea_front,
        "TypeA_back": typea_back,
    }
    thresholds = {
        "TypeB_back": 4,
        "TypeB_front": 5,
        "TypeA_front": 4,
        "TypeA_back": 3,
    }
    eligible = [
        (kind, score)
        for kind, score in scores.items()
        if score >= thresholds[kind]
    ]
    best_kind, best_score = max(
        eligible if eligible else scores.items(),
        key=lambda pair: pair[1],
    )

    side = "unknown"
    version = "UNKNOWN"
    if best_kind == "TypeB_back" and best_score >= thresholds["TypeB_back"]:
        side, version = "back", "TypeB"
    elif best_kind == "TypeB_front" and best_score >= thresholds["TypeB_front"]:
        side, version = "front", "TypeB"
    elif best_kind == "TypeA_front" and best_score >= thresholds["TypeA_front"]:
        side, version = "front", "TypeA"
    elif best_kind == "TypeA_back" and best_score >= thresholds["TypeA_back"]:
        side, version = "back", "TypeA"

    return {
        "is_identity_document": side != "unknown",
        "side": side,
        "version": version,
        "score": int(best_score),
        "scores": scores,
        "evidence": sorted(set(evidence)),
        "qr_found": bool(qr_found),
    }


def validate_ci_document(meta: dict, blurry: bool, items: list[dict], mrz_info: dict, qr_found: bool) -> dict:
    classification = classify_ci_image(items, mrz_info, qr_found)
    warnings = quality_warnings(meta, blurry, items)
    reasons: list[str] = []

    if not meta.get("doc_detected") and not classification["is_identity_document"]:
        reasons.append("No se detecto el contorno del carnet.")
    if not classification["is_identity_document"]:
        reasons.append("La imagen no parece ser una cedula de identidad boliviana.")
    if len(items) < 3:
        reasons.append("No se pudo leer suficiente texto del documento.")
    if average_confidence(items) < 0.20:
        reasons.append("La confianza del OCR es demasiado baja.")

    return {
        **classification,
        "valid": len(reasons) == 0,
        "reasons": reasons,
        "warnings": warnings,
    }


def build_ocr_payload(
    processed: np.ndarray,
    meta: dict,
    blurry: bool,
    blur_threshold: float,
    ci_type: str,
    mrz_info: dict,
    items: list[dict],
) -> dict:
    ocr_conf = average_confidence(items)
    qr_found = detect_qr_code(processed)
    validation = validate_ci_document(meta, blurry, items, mrz_info, qr_found)
    resolved_ci_type = validation["version"] if validation["version"] != "UNKNOWN" else ci_type

    return {
        "ok": True,
        "doc_detected": bool(meta["doc_detected"]),
        "blur_score": float(meta["blur_score"]),
        "blurry": bool(blurry),
        "blur_threshold": float(blur_threshold),

        "ci_type": resolved_ci_type,
        "mrz_found": bool(mrz_info["mrz_found"]),
        "mrz_conf": float(mrz_info["mrz_conf"]),
        "mrz_sample": mrz_info["mrz_sample"],
        "mrz_lines": mrz_info.get("mrz_lines", []),
        "mrz_text": mrz_info.get("mrz_text"),
        "mrz_document_number": mrz_info.get("mrz_document_number"),
        "doc_area_ratio": meta.get("doc_area_ratio"),
        "doc_aspect_ratio": meta.get("doc_aspect_ratio"),
        "processed_width": meta.get("processed_width"),
        "processed_height": meta.get("processed_height"),
        "ocr_confidence": ocr_conf,
        "quality_score": quality_score(meta, blurry, items),
        "quality_warnings": quality_warnings(meta, blurry, items),
        "validation": validation,
        "is_identity_document": bool(validation["is_identity_document"]),
        "detected_side": validation["side"],
        "detected_version": validation["version"],
        "qr_found": bool(qr_found),
        "ocr_text": text_from_items(items),

        "items": items,
    }


@app.get("/health")
def health():
    return {"ok": True}


@app.on_event("startup")
def warmup_ocr_engine():
    if os.getenv("OCR_PRELOAD", "1") == "0":
        return
    get_paddle_reader()


@app.post("/preprocess-image")
async def preprocess_image(
    file: UploadFile = File(...),
    blur_threshold: float = Query(110.0, description="Umbral: menor = más borroso (típico 80-160)"),
    annotate: bool = Query(False, description="Si true, dibuja info sobre la imagen para debug"),
    as_json: bool = Query(False, description="Si true, devuelve JSON en vez de imagen"),
    detect_type: bool = Query(True, description="Si true, intenta clasificar TypeA/TypeB por MRZ"),
):
    """
    Devuelve:
    - Imagen tratada (recortada/rectificada) por defecto
    - Meta: doc_detected, blur_score, blurry
    - Y si detect_type=true: ci_type (TypeA/TypeB), mrz_found
    """
    data = await file.read()
    img = decode_upload_image(data)

    if img is None:
        return JSONResponse({"ok": False, "message": "No se pudo leer la imagen"}, status_code=400)

    processed, meta = preprocess_document(img)

    blur_score = float(meta["blur_score"])
    blurry = blur_score < float(blur_threshold)

    mrz_info = empty_mrz_info()

    if detect_type and should_attempt_ocr(meta):
        mrz_info = detect_mrz(processed)

    ci_type = detect_ci_type(detect_type, meta, mrz_info)

    meta_out = {
        "ok": True,
        "doc_detected": bool(meta["doc_detected"]),
        "blur_score": blur_score,
        "blurry": bool(blurry),
        "blur_threshold": float(blur_threshold),
        "ci_type": ci_type,
        "mrz_found": bool(mrz_info["mrz_found"]),
        "mrz_conf": float(mrz_info["mrz_conf"]),
        "mrz_sample": mrz_info["mrz_sample"],
        "mrz_lines": mrz_info.get("mrz_lines", []),
        "mrz_text": mrz_info.get("mrz_text"),
        "mrz_document_number": mrz_info.get("mrz_document_number"),
        "doc_area_ratio": meta.get("doc_area_ratio"),
        "doc_aspect_ratio": meta.get("doc_aspect_ratio"),
        "processed_width": meta.get("processed_width"),
        "processed_height": meta.get("processed_height"),
    }

    if annotate:
        # SOLO si tú lo pides
        txt1 = f"doc_detected={meta_out['doc_detected']} ci_type={meta_out['ci_type']}"
        txt2 = f"blur={meta_out['blur_score']:.1f} thr={meta_out['blur_threshold']:.1f} blurry={meta_out['blurry']} mrz={meta_out['mrz_found']}"
        cv2.putText(processed, txt1, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(processed, txt2, (12, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    if as_json:
        return meta_out

    ok, buf = cv2.imencode(".png", processed)
    if not ok:
        return JSONResponse({"ok": False, "message": "No se pudo codificar la imagen"}, status_code=500)

    headers = {
        "X-Doc-Detected": "1" if meta_out["doc_detected"] else "0",
        "X-Blur-Score": f"{meta_out['blur_score']:.3f}",
        "X-Blurry": "1" if meta_out["blurry"] else "0",
        "X-CI-Type": meta_out["ci_type"],
        "X-MRZ-Found": "1" if meta_out["mrz_found"] else "0",
        "X-MRZ-Conf": f"{meta_out['mrz_conf']:.3f}",
    }

    return Response(content=buf.tobytes(), media_type="image/png", headers=headers)



def bbox_to_json(bbox):
    if hasattr(bbox, "tolist"):
        bbox = bbox.tolist()
    out = []
    for pt in bbox:
        x, y = pt
        out.append([int(x), int(y)])
    return out


@app.post("/preprocess-ocr")
async def preprocess_ocr(
    file: UploadFile = File(...),
    blur_threshold: float = Query(110.0),
    detect_type: bool = Query(True, description="TypeA/TypeB por MRZ (mejor con el reverso)"),
    return_processed_image_base64: bool = Query(False, description="Devuelve imagen tratada en base64 (debug)"),
):
    """
    Devuelve JSON con:
    - Imagen tratada (opcional base64)
    - Meta de doc_detected + blur
    - Clasificación TypeA/TypeB
    - OCR items (texto, conf, bbox) del carnet ya rectificado
    """
    started_at = time.perf_counter()
    timings_ms: dict[str, int] = {}

    def mark_timing(name: str, step_started_at: float) -> float:
        timings_ms[name] = int((time.perf_counter() - step_started_at) * 1000)
        return time.perf_counter()

    step_started_at = time.perf_counter()
    data = await file.read()
    step_started_at = mark_timing("read_upload", step_started_at)
    img = decode_upload_image(data)
    step_started_at = mark_timing("decode_image", step_started_at)

    if img is None:
        return JSONResponse({"ok": False, "message": "No se pudo leer la imagen"}, status_code=400)

    processed, meta = preprocess_document(img)
    step_started_at = mark_timing("preprocess", step_started_at)

    blur_score = float(meta["blur_score"])
    blurry = blur_score < float(blur_threshold)

    mrz_info = empty_mrz_info()

    items = []
    if should_attempt_ocr(meta):
        items = run_ocr_items(processed)
    step_started_at = mark_timing("ocr", step_started_at)

    if detect_type:
        mrz_info = detect_mrz_from_items(items)
        if not mrz_info["mrz_found"] and should_attempt_ocr(meta):
            provisional = classify_ci_image(items, mrz_info, detect_qr_code(processed))
            if should_run_mrz_fallback(provisional):
                mrz_info = detect_mrz(processed)
    step_started_at = mark_timing("mrz", step_started_at)

    ci_type = detect_ci_type(detect_type, meta, mrz_info)

    if items:
        items = append_mrz_items(items, mrz_info, processed.shape)

    out = build_ocr_payload(
        processed=processed,
        meta=meta,
        blurry=blurry,
        blur_threshold=float(blur_threshold),
        ci_type=ci_type,
        mrz_info=mrz_info,
        items=items,
    )
    timings_ms["total"] = int((time.perf_counter() - started_at) * 1000)
    out["timings_ms"] = timings_ms

    if return_processed_image_base64:
        ok, buf = cv2.imencode(".png", processed)
        if ok:
            import base64
            out["processed_image_base64_png"] = base64.b64encode(buf.tobytes()).decode("ascii")

    return out
