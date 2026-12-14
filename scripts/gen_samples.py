"""Generate the sample images used by the browser demo and the CLI examples.

Inputs: scikit-image 0.26.0 sample photos (see THIRD_PARTY_NOTICES.md,
section 6) and Pillow's default font. Outputs:
  web/samples/{chelsea,coffee,astronaut,rocket}.jpg  thumbnails (<= 400 px), JPEG q85
  examples/chelsea.ppm                               full size, binary PPM
  examples/coffee.bmp                                resized to 300x200, BMP
  examples/digit3.ppm                                the digit "3" drawn like the MNIST test inputs

Run: .cache/venv/Scripts/python scripts/gen_samples.py
"""

import os
import sys

import skimage.data
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT  # noqa: E402
from gen_model_tests import draw_digit  # noqa: E402


def main():
    web = os.path.join(ROOT, "web", "samples")
    ex = os.path.join(ROOT, "examples")
    os.makedirs(web, exist_ok=True)
    os.makedirs(ex, exist_ok=True)
    for name in ["chelsea", "coffee", "astronaut", "rocket"]:
        im = Image.fromarray(getattr(skimage.data, name)()).convert("RGB")
        im.thumbnail((400, 400))
        im.save(os.path.join(web, f"{name}.jpg"), quality=85)
    Image.fromarray(skimage.data.chelsea()).save(os.path.join(ex, "chelsea.ppm"))
    Image.fromarray(skimage.data.coffee()).resize((300, 200)).save(os.path.join(ex, "coffee.bmp"))
    digit = draw_digit(3)[0, 0].astype("uint8")
    Image.fromarray(digit, "L").convert("RGB").save(os.path.join(ex, "digit3.ppm"))
    print("wrote web/samples/*.jpg and examples/*")


if __name__ == "__main__":
    main()
