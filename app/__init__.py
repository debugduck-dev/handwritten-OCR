"""FastAPI web application for InkMath handwritten math recognition."""

import os as _os

# Defence in depth against decompression bombs: OpenCV reads this cap once, when cv2 is first
# imported, so it is set here (the package runs before app.server imports cv2). The main guard is
# app.security.check_image_dimensions; this only backs it up with OpenCV's own limit.
try:
    _mpix = float(_os.environ.get("INKMATH_MAX_IMAGE_MPIX", "40"))
except ValueError:
    _mpix = 40.0
if _mpix > 0:
    _os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(int(_mpix * 1_000_000)))
