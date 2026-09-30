import cairosvg

"""cairosvg.svg2png(
    url=r".\reports\MLP\mlp_loss_curve.svg", \
    write_to=r".\reports\MLP\out.png", \
    dpi=300)"""

from PIL import Image
import io

# 1. Calculate your required scaling factor
# Standard screen resolution is 96 DPI. To reach 300 DPI, you need ~3.125x more pixels.
scale_factor = 300 / 96

# 2. Render the SVG to an in-memory PNG bytes buffer at high resolution
png_data = cairosvg.svg2png(
    url=r".\reports\MLP\mlp_loss_curve_base.svg",
    scale=scale_factor
)

# 3. Open the high-res image data with Pillow
image = Image.open(io.BytesIO(png_data))

# 4. Save the final PNG while embedding the 300 DPI metadata
image.save(r".\reports\MLP\mlp_loss_curve_base.png", "PNG", dpi=(300, 300))