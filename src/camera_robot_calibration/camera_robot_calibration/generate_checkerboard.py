#!/usr/bin/env python3
"""
Generate a Checkerboard Calibration Pattern with Border and Save as PDF

This script creates a checkerboard image with alternating black and white squares
and adds a white border around it. You can specify the number of squares in each direction,
the size of each square in pixels, and the border width (in pixels). The resulting image is saved as a PDF.
"""

import numpy as np
import matplotlib.pyplot as plt

def generate_checkerboard(num_squares_row, num_squares_col, square_size=50):
    """
    Generates a checkerboard pattern.
    
    Parameters:
      num_squares_row: Number of squares vertically.
      num_squares_col: Number of squares horizontally.
      square_size: Size (in pixels) of each square.
      
    Returns:
      A 2D numpy array representing the checkerboard image.
    """
    # Create an alternating pattern using indices.
    board = (np.indices((num_squares_row, num_squares_col)).sum(axis=0) % 2)
    # Upscale the board using the Kronecker product.
    checkerboard = np.kron(board, np.ones((square_size, square_size)))
    return checkerboard

def add_border(image, border_width=20, border_color=1):
    """
    Adds a border around the image.
    
    Parameters:
      image: 2D numpy array representing the image.
      border_width: Width of the border in pixels.
      border_color: Color value of the border (1 for white if the image is in 0-1 scale).
      
    Returns:
      The image padded with a border.
    """
    # np.pad pads the image. The pad_width is applied to top, bottom, left, and right.
    bordered_image = np.pad(image, pad_width=border_width, mode='constant', constant_values=border_color)
    return bordered_image

def main():
    # Define parameters.
    num_squares_row = 8    # Number of squares vertically.
    num_squares_col = 10   # Number of squares horizontally.
    square_size = 50       # Size of each square in pixels.
    border_width = 20      # Border width in pixels.
    
    # Generate the checkerboard.
    cb_image = generate_checkerboard(num_squares_row, num_squares_col, square_size)
    
    # Add a white border around the checkerboard.
    cb_image_with_border = add_border(cb_image, border_width=border_width, border_color=1)
    
    # Plot the checkerboard with border.
    plt.figure(figsize=((num_squares_col * square_size + 2*border_width)/100, 
                         (num_squares_row * square_size + 2*border_width)/100))
    plt.imshow(cb_image_with_border, cmap='gray', interpolation='nearest')
    plt.axis('off')
    plt.title("Checkerboard Calibration Pattern with Border")
    
    # Save the figure as a PDF.
    output_filename = "checkerboard_with_border.pdf"
    plt.savefig(output_filename, bbox_inches='tight', pad_inches=0)
    plt.close()
    print("Checkerboard with border saved as", output_filename)

if __name__ == '__main__':
    main()
