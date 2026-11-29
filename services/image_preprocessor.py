import cv2
import numpy as np
from PIL import Image
from typing import Tuple, List, Dict, Any, Optional

def correct_rotation_and_skew(image: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Detects and corrects document skew using minimum area bounding rectangle
    on foreground ink contours.
    Returns: (deskewed_image, detected_angle)
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Invert and threshold to find ink pixels
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Find coordinates of all foreground pixels
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 50:
        return image, 0.0

    # minAreaRect gives the minimum bounding rectangle of the text
    rect = cv2.minAreaRect(coords)
    angle = rect[-1]

    # Normalize angle to [-45, 45] degrees
    if angle < -45:
        angle = -(90 + angle)
    elif angle > 45:
        angle = 90 - angle

    # Only deskew if angle is significant but reasonable for document rotation
    if abs(angle) > 0.5 and abs(angle) < 45.0:
        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        deskewed = cv2.warpAffine(
            image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        return deskewed, round(float(angle), 2)

    return image, 0.0

def detect_and_crop_document(image: np.ndarray) -> Tuple[np.ndarray, bool]:
    """
    Detects document boundaries against background surfaces (e.g. desks, tablecloths)
    and crops to the primary document canvas.
    Returns: (cropped_image, was_cropped)
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Edge detection
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 30, 150)

    # Dilate edges to close gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilated = cv2.dilate(edged, kernel, iterations=2)

    contours, _ = cv2.findContours(dilated, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image, False

    # Find the largest contour by area
    h, w = gray.shape
    total_area = h * w
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for c in contours[:5]:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        area = cv2.contourArea(c)

        # Document must be at least 35% of image area but not 100% (the entire frame)
        if 0.35 * total_area < area < 0.98 * total_area:
            x, y, cw, ch = cv2.boundingRect(c)
            # Add safety margin
            pad_x = int(0.01 * cw)
            pad_y = int(0.01 * ch)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(w, x + cw + pad_x)
            y2 = min(h, y + ch + pad_y)

            cropped = image[y1:y2, x1:x2]
            return cropped, True

    return image, False

def remove_shadows_and_noise(gray: np.ndarray) -> np.ndarray:
    """
    Flattens uneven illumination, removes phone shadows, and suppresses noise.
    Uses morphological background division.
    """
    # Morphological dilation with large kernel estimates illumination background
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    bg = cv2.morphologyEx(gray, cv2.MORPH_DILATE, kernel)
    
    # Difference / division flattens shadows
    diff = 255 - cv2.absdiff(gray, bg)
    norm = cv2.normalize(diff, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC1)
    
    # Median filter to eliminate isolated salt-and-pepper grain
    denoised = cv2.medianBlur(norm, 3)
    return denoised

def enhance_contrast_and_sharpness(gray: np.ndarray) -> np.ndarray:
    """
    Applies CLAHE (Contrast Limited Adaptive Histogram Equalization)
    and unsharp masking to make faint ballpoint pen strokes sharp and clear.
    """
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    contrast = clahe.apply(gray)

    # Unsharp mask
    gaussian = cv2.GaussianBlur(contrast, (0, 0), sigmaX=2.0)
    sharpened = cv2.addWeighted(contrast, 1.4, gaussian, -0.4, 0)
    return sharpened

def adaptive_binarize(gray: np.ndarray) -> np.ndarray:
    """
    Generates high-contrast binarized version using adaptive Gaussian thresholding.
    """
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 17, 9
    )

def segment_handwritten_lines(gray_img: np.ndarray, binary_img: np.ndarray) -> List[np.ndarray]:
    """
    Segments handwritten text blocks into individual line crops for TrOCR processing.
    TrOCR is designed to process individual text lines rather than full pages.
    Uses horizontal projection profile with morphological smearing.
    """
    h, w = binary_img.shape
    # Invert binary: text is 255, background 0
    inv = 255 - binary_img

    # Smear horizontally to merge characters on the same line into single bands
    kernel_w = max(15, w // 40)
    smear_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 3))
    smeared = cv2.morphologyEx(inv, cv2.MORPH_DILATE, smear_kernel)

    # Horizontal projection profile: sum pixel intensities across rows
    proj = np.sum(smeared, axis=1) / 255.0

    # Identify line intervals
    lines = []
    in_line = False
    start_y = 0
    min_line_height = max(12, int(h * 0.015))

    threshold = 0.03 * w  # threshold of row ink density
    for y, count in enumerate(proj):
        if not in_line and count > threshold:
            in_line = True
            start_y = y
        elif in_line and count <= threshold:
            in_line = False
            line_h = y - start_y
            if line_h >= min_line_height:
                # Add vertical padding
                pad = int(line_h * 0.15)
                y1 = max(0, start_y - pad)
                y2 = min(h, y + pad)
                line_crop = gray_img[y1:y2, 0:w]
                lines.append(line_crop)

    if in_line and (h - start_y) >= min_line_height:
        line_crop = gray_img[start_y:h, 0:w]
        lines.append(line_crop)

    # If line segmentation found sensible lines, return them; otherwise return full image
    return lines if len(lines) >= 1 else [gray_img]

def preprocess_medical_image(pil_img: Image.Image) -> Dict[str, Any]:
    """
    Comprehensive preprocessing pipeline for handwritten medical documents:
    1. RGB conversion & array conversion.
    2. Rotation & deskew correction.
    3. Document boundary crop (if borders detected).
    4. Shadow & illumination removal.
    5. CLAHE contrast & unsharp sharpness enhancement.
    6. Adaptive Gaussian binarization.
    7. Line strip extraction for TrOCR.
    """
    arr = np.array(pil_img.convert("RGB"))
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    # 1. Deskew
    deskewed, angle = correct_rotation_and_skew(bgr)

    # 2. Document boundary detection & crop
    cropped, was_cropped = detect_and_crop_document(deskewed)

    # 3. Convert to grayscale & DPI normalization (scale standard width to ~1600px if smaller)
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if w < 1200:
        scale = 1400.0 / w
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # 4. Remove shadows and uneven phone lighting
    flattened = remove_shadows_and_noise(gray)

    # 5. Enhance contrast and sharpness
    enhanced = enhance_contrast_and_sharpness(flattened)

    # 6. Adaptive binarization
    binary = adaptive_binarize(enhanced)

    # 7. Extract line segments
    line_strips = segment_handwritten_lines(enhanced, binary)

    return {
        "processed_gray": enhanced,
        "binary": binary,
        "line_strips": line_strips,
        "deskew_angle": angle,
        "was_cropped": was_cropped,
        "line_count": len(line_strips)
    }
