#!/usr/bin/env python3
import cv2
import cv2.aruco as aruco
import numpy as np
from PIL import Image

def cm2px(cm, dpi):
    return round((cm / 2.54) * dpi)

def generate_charuco(w_px, h_px, sx, sy, sq_m, mk_m, dictionary):
    board = aruco.CharucoBoard_create(sx, sy, sq_m, mk_m, dictionary)
    return board.draw((w_px, h_px), marginSize=0, borderBits=1)

def generate_aruco_grid(w_px, h_px, sx, sy, mk_m, sep_m, dictionary):
    board = aruco.GridBoard_create(sx, sy, mk_m, sep_m, dictionary)
    return board.draw((w_px, h_px), marginSize=0, borderBits=1)

def generate_checkerboard(w_px, h_px, sx, sy):
    img = np.full((h_px, w_px), 255, dtype=np.uint8)
    cell_w = w_px / sx
    cell_h = h_px / sy
    for i in range(sy):
        for j in range(sx):
            if (i + j) % 2 == 0:
                x0, y0 = int(j*cell_w), int(i*cell_h)
                x1, y1 = int((j+1)*cell_w), int((i+1)*cell_h)
                img[y0:y1, x0:x1] = 0
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

def main():
    # desired board region: 21.5×27 cm printed at 300 dpi
    BOARD_W_CM, BOARD_H_CM, DPI = 21.5, 27.0, 300
    # A3 paper size 29.7×42 cm
    A3_W_CM, A3_H_CM = 29.7, 42.0
    # Charuco / ArUco / checker layout: 5×7 squares
    SQUARES_X, SQUARES_Y = 4, 6

    # pixel dimensions
    bw_px = cm2px(BOARD_W_CM, DPI)
    bh_px = cm2px(BOARD_H_CM, DPI)
    a3w_px = cm2px(A3_W_CM, DPI)
    a3h_px = cm2px(A3_H_CM, DPI)

    # real‑world sizes in meters (for ArUco APIs)
    square_len_m = (BOARD_H_CM / 100.0) / SQUARES_Y
    marker_len_m = square_len_m * 0.85#(0.215 / 0.27) 
    sep_m        = square_len_m - marker_len_m

    # dictionary = aruco.getPredefinedDictionary(aruco.DICT_6X6_250)
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_5X5_100)

    patterns = [
        ("charuco_A3_21p5x27cm.png",
         lambda: generate_charuco(bw_px, bh_px, SQUARES_X, SQUARES_Y,
                                  square_len_m, marker_len_m, dictionary)),
        ("aruco_A3_21p5x27cm.png",
         lambda: generate_aruco_grid(bw_px, bh_px, SQUARES_X, SQUARES_Y,
                                     marker_len_m, sep_m, dictionary)),
        ("checkerboard_A3_21p5x27cm.png",
         lambda: generate_checkerboard(bw_px, bh_px, SQUARES_X, SQUARES_Y))
    ]

    for filename, gen in patterns:
        board_img = gen()
        # create white A3 canvas
        canvas = Image.new('RGB', (a3w_px, a3h_px), 'white')
        # convert BGR→RGB and to PIL
        pil_img = Image.fromarray(cv2.cvtColor(board_img, cv2.COLOR_BGR2RGB))
        # center paste
        x0 = (a3w_px - bw_px) // 2
        y0 = (a3h_px - bh_px) // 2
        canvas.paste(pil_img, (x0, y0))
        # save with DPI metadata
        canvas.save(filename, dpi=(DPI, DPI))
        print(f"Saved '{filename}' → board {bw_px}×{bh_px}px centered on A3 {a3w_px}×{a3h_px}px")

if __name__ == "__main__":
    main()
