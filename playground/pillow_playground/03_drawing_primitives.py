# 03_drawing_primitives.py

from PIL import Image, ImageDraw

my_rectangle = Image.new("L", (64, 64), 0)
draw = ImageDraw.Draw(my_rectangle)

draw.rectangle(
    [10, 10, 50, 30],
    fill = 255
)

my_rectangle.save("my_rectangle.png")