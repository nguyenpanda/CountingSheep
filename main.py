import random
import argparse
from pathlib import Path
import time
from nguyenpanda.swan import red, green

import sheep

IMG_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')


def get_screen_size():
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        sw = root.winfo_screenwidth()
        sh = root.winfo_screenheight()
        root.destroy()
        return int(sw), int(sh)
    except Exception:
        return 1366, 768


def main():
    parser = argparse.ArgumentParser(description='Run Sheep GUI for white spread analysis')
    parser.add_argument(
        '--dataset', '-d',
        type=str,
        default='dataset',
        help='Path to the top-level dataset folder containing images'
    )
    parser.add_argument(
        '--topk', '-k',
        type=int,
        default=5,
        help='Number of top candidates to consider for ranking'
    )
    parser.add_argument(
        '--shuffle', action='store_true',
        help='Shuffle images before running the GUI'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default=f'output/{time.strftime("%Y%m%d_%H%M%S")}',
        help='Output directory for results'
    )
    parser.add_argument(
        '--file', '-f', 
        type=str,
        help='Process a single image file instead of a dataset folder'
    )
    parser.add_argument(
        '--csv', action='store_true',
        help='Result output in a single CSV file instead of separate files per image'
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists() or not dataset_path.is_dir():
        print(red(f'Dataset folder "{dataset_path}" does not exist or is not a directory.'))
        return

    if args.file:
        img_path = Path(args.file)
        if not img_path.exists() or not img_path.is_file():
            print(red(f'Image file "{img_path}" does not exist or is not a file.'))
            return
        IMG_ROOT = [img_path]
    else:
        IMG_ROOT = [p for p in dataset_path.rglob('*') if p.suffix.lower() in IMG_EXTENSIONS]
        IMG_ROOT = sorted(IMG_ROOT)
        
    if not IMG_ROOT:
        print(red(f'No images found in "{dataset_path}"'))
        return

    if args.shuffle:
        random.shuffle(IMG_ROOT)
        print(green('Images shuffled.'))

    print(green('Launching Sheep GUI App...'))
    gui = sheep.gui.GUI(IMG_ROOT, topk=args.topk, output_path=args.output, csv_mode=args.csv)
    try:
        gui.run()
    except Exception as e:
        print(red(e))


if __name__ == '__main__':
    main()
