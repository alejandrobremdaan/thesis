# 02_hello_pillow.py
# Learn how to create and save white and black images
from PIL import Image

# creates a black image
my_black_image = Image.new("L", (16, 16), 0)

# creates a white image
my_white_image = Image.new("L", (16, 16), 255)

my_white_image.save("my_white_image.png")
my_black_image.save("my_black_image.png")