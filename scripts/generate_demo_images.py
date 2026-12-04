"""Generate synthetic Egyptian license plate and emergency vehicle demo images."""

from __future__ import annotations

from pathlib import Path

import arabic_reshaper
import cv2
import numpy as np
from bidi.algorithm import get_display
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "test_images"

FONT_CANDIDATES = (
    Path(r"C:\Windows\Fonts\arial.ttf"),
    Path(r"C:\Windows\Fonts\tahoma.ttf"),
    Path(r"C:\Windows\Fonts\tahomabd.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if path.is_file():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _shape(text: str) -> str:
    return get_display(arabic_reshaper.reshape(text))


def create_egyptian_plate_image(
    letters: str,
    digits: str,
    output_path: Path,
) -> None:
    """Render a clean Egyptian-style license plate centered on a bumper canvas for YOLO + OCR."""
    width, height = 800, 420
    img = Image.new("RGB", (width, height), (48, 54, 64))
    draw = ImageDraw.Draw(img)

    # Centered plate bounds with generous outer bumper margin so YOLO detects full plate
    px1, py1, px2, py2 = 160, 90, width - 160, height - 90
    draw.rounded_rectangle((px1, py1, px2, py2), radius=14, fill=(248, 250, 252), outline=(20, 24, 32), width=5)

    # Blue Egyptian top banner strip
    banner_bottom = py1 + 64
    draw.rounded_rectangle((px1 + 4, py1 + 4, px2 - 4, banner_bottom), radius=10, fill=(25, 95, 190))

    font_header = _load_font(28)
    font_plate = _load_font(66)

    draw.text((px1 + 32, py1 + 16), "EGYPT", font=font_header, fill=(255, 255, 255))
    draw.text((px2 - 108, py1 + 12), _shape("مصر"), font=font_header, fill=(255, 255, 255))

    # Vertical divider between digits (left) and Arabic letters (right)
    mid_x = (px1 + px2) // 2 - 8
    draw.line([(mid_x, banner_bottom + 6), (mid_x, py2 - 8)], fill=(45, 55, 72), width=3)

    # Left half: Arabic-Indic digits with generous left padding
    digits_box = draw.textbbox((0, 0), digits, font=font_plate)
    dw = digits_box[2] - digits_box[0]
    dh = digits_box[3] - digits_box[1]
    dx = px1 + 24 + ((mid_x - (px1 + 24) - dw) // 2)
    dy = banner_bottom + ((py2 - banner_bottom - dh) // 2) - 6
    draw.text((dx, dy), digits, font=font_plate, fill=(15, 23, 42))

    # Right half: Isolated Arabic letters
    spaced_letters = " ".join(letters.split())
    shaped_letters = _shape(spaced_letters)
    letters_box = draw.textbbox((0, 0), shaped_letters, font=font_plate)
    lw = letters_box[2] - letters_box[0]
    lh = letters_box[3] - letters_box[1]
    lx = mid_x + ((px2 - 20 - mid_x - lw) // 2)
    ly = banner_bottom + ((py2 - banner_bottom - lh) // 2) - 6
    draw.text((lx, ly), shaped_letters, font=font_plate, fill=(15, 23, 42))

    bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path), bgr)


def create_emergency_ambulance_demo(output_path: Path) -> None:
    """Create a synthetic ambulance scene with white body and red/blue roof lightbar."""
    canvas = np.full((480, 720, 3), (55, 65, 75), dtype=np.uint8)
    # Road asphalt
    cv2.rectangle(canvas, (0, 340), (720, 480), (40, 42, 46), -1)
    # White ambulance body
    cv2.rectangle(canvas, (140, 120), (580, 380), (242, 245, 248), -1)
    cv2.rectangle(canvas, (140, 120), (580, 380), (190, 195, 200), 3)
    # Red emergency stripe & cross
    cv2.rectangle(canvas, (140, 260), (580, 286), (20, 25, 220), -1)
    cv2.rectangle(canvas, (345, 175), (375, 245), (20, 25, 220), -1)
    cv2.rectangle(canvas, (325, 195), (395, 225), (20, 25, 220), -1)
    # Windshield
    cv2.rectangle(canvas, (210, 150), (510, 215), (45, 55, 65), -1)
    # Dual Red + Blue roof beacon bar inside top 30% roof band
    cv2.rectangle(canvas, (240, 128), (355, 152), (0, 0, 255), -1)
    cv2.rectangle(canvas, (365, 128), (480, 152), (255, 40, 0), -1)
    cv2.putText(
        canvas,
        "AMBULANCE 123",
        (245, 330),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (20, 25, 220),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(output_path), canvas)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    create_egyptian_plate_image("ا ب ج", "١٢٣", OUTPUT_DIR / "resident_plate_zain.jpg")
    create_egyptian_plate_image("س م ر", "٤٥٦٧", OUTPUT_DIR / "resident_plate_samar.jpg")
    create_egyptian_plate_image("م ج د", "٩٩٩", OUTPUT_DIR / "unknown_plate_visitor.jpg")
    create_emergency_ambulance_demo(OUTPUT_DIR / "emergency_ambulance_demo.jpg")
    print(f"Generated demo images in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
